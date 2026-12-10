#include "models.h"

void llama_model_gemma::load_arch_hparams(llama_model_loader & ml) {
    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, hparams.f_norm_rms_eps);

    switch (hparams.n_layer()) {
        case 18: type = LLM_TYPE_2B; break;
        case 28: type = LLM_TYPE_7B; break;
        default: type = LLM_TYPE_UNKNOWN;
   }
}

void llama_model_gemma::load_arch_tensors(llama_model_loader &) {
    LLAMA_LOAD_LOCALS;

    tok_embd = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), {n_embd, n_vocab}, 0);

    // output
    output_norm = create_tensor(tn(LLM_TENSOR_OUTPUT_NORM, "weight"), {n_embd}, 0);
    output      = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD,  "weight"), {n_embd, n_vocab}, TENSOR_DUPLICATED); // same as tok_embd, duplicated to allow offloading

    for (int i = 0; i < n_layer; ++i) {
        auto & layer = layers[i];

        layer.attn_norm = create_tensor(tn(LLM_TENSOR_ATTN_NORM, "weight", i), {n_embd}, 0);

        create_tensor_qkv(layer, i, n_embd, n_embd_head_k * n_head, n_embd_k_gqa, n_embd_v_gqa, 0);
        layer.wo = create_tensor(tn(LLM_TENSOR_ATTN_OUT, "weight", i), {n_embd_head_k * n_head, n_embd}, 0);

        layer.ffn_norm = create_tensor(tn(LLM_TENSOR_FFN_NORM, "weight", i), {n_embd}, 0);
        layer.ffn_gate = create_tensor(tn(LLM_TENSOR_FFN_GATE, "weight", i), {n_embd,   n_ff}, 0);
        layer.ffn_up   = create_tensor(tn(LLM_TENSOR_FFN_UP,   "weight", i), {n_embd,   n_ff}, 0);
        layer.ffn_down = create_tensor(tn(LLM_TENSOR_FFN_DOWN, "weight", i), {  n_ff, n_embd}, 0);
    }
}

std::unique_ptr<llm_graph_context> llama_model_gemma::build_arch_graph(const llm_graph_params & params) const {
    return std::make_unique<graph>(params);
}

llama_model_gemma::graph::graph(const llm_graph_params & params, const action_expert * action) : llm_graph_context(params) {
    const int64_t n_embd_head = hparams.n_embd_head_v();

    ggml_tensor * cur;
    ggml_tensor * inpL;

    const bool use_adarms = action != nullptr;
    ggml_tensor * inp_pos;
    ggml_tensor * inp_out_ids = nullptr;
    llm_graph_input_attn_kv * inp_attn = nullptr;
    ggml_tensor * action_mask = nullptr;
    if (use_adarms) {
        GGML_ASSERT(action->layers.size() == size_t(n_layer));
        inpL = action->embeddings;
        inp_pos = action->positions;
        auto * cond = action->condition;
        auto * mask = action->mask;
        GGML_ASSERT(inpL->type == GGML_TYPE_F32 && inpL->ne[1] == n_tokens && inpL->ne[2] == 1 && inpL->ne[3] == 1);
        GGML_ASSERT(cond->type == GGML_TYPE_F32 && cond->ne[0] == inpL->ne[0] &&
                    cond->ne[1] == 1 && cond->ne[2] == 1 && cond->ne[3] == 1);
        GGML_ASSERT(inp_pos->type == GGML_TYPE_I32 && inp_pos->ne[0] == n_tokens &&
                    inp_pos->ne[1] == 1 && inp_pos->ne[2] == 1 && inp_pos->ne[3] == 1);
        GGML_ASSERT(mask->type == GGML_TYPE_F32 && mask->ne[1] == n_tokens && mask->ne[2] == 1 && mask->ne[3] == 1);
        action_mask = cparams.flash_attn ? ggml_cast(ctx0, mask, GGML_TYPE_F16) : mask;
    } else {
        inpL = build_inp_embd(model.tok_embd, sqrtf(n_embd));
        cb(inpL, "after_embd_scale", -1);
        inp_pos = build_inp_pos();
        inp_attn = build_attn_inp_kv();
        inp_out_ids = build_inp_out_ids();
    }

    auto adaptive_norm = [&](ggml_tensor * x, const adarms_weights & w, ggml_tensor * & gate) {
        const auto width = x->ne[0];
        GGML_ASSERT(w.kernel->ne[0] == width && w.kernel->ne[1] == 3 * width &&
                    w.kernel->ne[2] == 1 && w.kernel->ne[3] == 1);
        GGML_ASSERT(w.bias->type == GGML_TYPE_F32 && w.bias->ne[0] == 3 * width &&
                    w.bias->ne[1] == 1 && w.bias->ne[2] == 1 && w.bias->ne[3] == 1);
        auto * modulation = ggml_add(ctx0, build_lora_mm(w.kernel, action->condition), w.bias);
        const auto bytes = width * ggml_element_size(modulation);
        auto * scale = ggml_view_1d(ctx0, modulation, width, 0);
        auto * shift = ggml_view_1d(ctx0, modulation, width, bytes);
        gate         = ggml_view_1d(ctx0, modulation, width, 2 * bytes);
        auto * normed = ggml_rms_norm(ctx0, x, 1e-6f);
        return ggml_add(ctx0, ggml_mul(ctx0, normed, ggml_scale_bias(ctx0, scale, 1.0f, 1.0f)), shift);
    };

    for (int il = 0; il < n_layer; ++il) {
        const auto & layer = use_adarms ? action->layers[il].weights : model.layers[il];
        ggml_tensor * gate = nullptr;
        cur = use_adarms ? adaptive_norm(inpL, action->layers[il].attn_norm, gate) :
            build_norm(inpL, layer.attn_norm, nullptr, LLM_NORM_RMS, il);
        cb(cur, "after_attn_norm", il);

        // self-attention
        {
            // compute Q and K and RoPE them
            auto [Qcur, Kcur, Vcur] = build_qkv(layer, cur,
                    n_embd_head, n_head, n_head_kv, il);

            Qcur = build_rope(Qcur, inp_pos, il);
            Kcur = build_rope(Kcur, inp_pos, il);

            cb(Qcur, "Qcur", il);
            cb(Kcur, "Kcur", il);
            cb(Vcur, "Vcur", il);

            Qcur = ggml_scale(ctx0, Qcur, 1.0f / sqrtf(float(n_embd_head)));
            cb(Qcur, "Qcur_scaled", il);

            if (use_adarms) {
                auto concat_prefix = [&](ggml_tensor * prefix, ggml_tensor * suffix) {
                    GGML_ASSERT(prefix->ne[0] == suffix->ne[0] && prefix->ne[1] == suffix->ne[1] &&
                                prefix->ne[2] + suffix->ne[2] == action_mask->ne[0] && prefix->ne[3] == 1);
                    if (!ggml_is_contiguous(prefix)) {
                        prefix = ggml_cont(ctx0, prefix);
                    }
                    if (prefix->type != suffix->type) {
                        prefix = ggml_cast(ctx0, prefix, suffix->type);
                    }
                    return ggml_concat(ctx0, prefix, suffix, 2);
                };
                auto * k = concat_prefix(action->layers[il].prefix_k, Kcur);
                auto * v = concat_prefix(action->layers[il].prefix_v, Vcur);
                cur = build_attn_mha(Qcur, k, v, nullptr, action_mask, nullptr, nullptr, nullptr, 0, 1.0f, il);
                cur = build_lora_mm(layer.wo, cur, layer.wo_s);
                cb(cur, "after_suffix_attn", il);
                cur = ggml_mul(ctx0, cur, gate);
            } else {
                cur = build_attn(inp_attn, layer.wo, nullptr, layer.wo_s,
                        Qcur, Kcur, Vcur, nullptr, nullptr, nullptr, 1.0f, il, !cparams.causal_attn);
            }
        }
        if (il == n_layer - 1 && inp_out_ids) {
            cur  = ggml_get_rows(ctx0,  cur, inp_out_ids);
            inpL = ggml_get_rows(ctx0, inpL, inp_out_ids);
        }
        ggml_tensor * sa_out = ggml_add(ctx0, cur, inpL);
        cb(sa_out, "sa_out", il);

        cur = use_adarms ? adaptive_norm(sa_out, action->layers[il].ffn_norm, gate) :
            build_norm(sa_out, layer.ffn_norm, nullptr, LLM_NORM_RMS, il);
        cb(cur, "ffn_norm", il);

        // feed-forward network
        {
            cur = build_ffn(cur,
                    layer.ffn_up,   NULL, NULL,
                    layer.ffn_gate, NULL, NULL,
                    layer.ffn_down, NULL, NULL,
                    NULL,
                    LLM_FFN_GELU, LLM_FFN_PAR, il);
            cb(cur, "ffn_out", il);
        }
        if (use_adarms) {
            cur = ggml_mul(ctx0, cur, gate);
        }
        cur = ggml_add(ctx0, cur, sa_out);

        if (!use_adarms) {
            cur = build_cvec(cur, il);
        }
        cb(cur, "l_out", il);

        // input for next layer
        inpL = cur;
    }
    if (use_adarms) {
        ggml_tensor * unused_gate = nullptr;
        res->t_embd = adaptive_norm(inpL, action->output_norm, unused_gate);
        cb(res->t_embd, "action_hidden", -1);
        ggml_build_forward_expand(gf, res->t_embd);
        return;
    }

    cur = build_norm(inpL, model.output_norm, nullptr, LLM_NORM_RMS, -1);
    cb(cur, "prefix_hidden", -1);
    res->t_embd = cur;

    // lm_head
    cur = build_lora_mm(model.output, cur, model.output_s);

    cb(cur, "result_output", -1);
    res->t_logits = cur;
}
