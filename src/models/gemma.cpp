#include "models.h"

void llama_model_gemma::load_arch_hparams(llama_model_loader & ml) {
    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, hparams.f_norm_rms_eps);

    ml.get_key(LLM_KV_PI05_ENABLED, pi05_enabled, false);
    if (pi05_enabled) {
        ml.get_key(LLM_KV_PI05_ACTION_DIM, pi05_action_dim, false);
        ml.get_key(LLM_KV_PI05_ACTION_HORIZON, pi05_action_horizon, false);
        ml.get_key(LLM_KV_PI05_MAX_TOKEN_LEN, pi05_max_token_len, false);
        if (hparams.n_layer() != 18 || hparams.n_embd != 2048 ||
            hparams.n_embd_head_k() != 256 || hparams.n_embd_head_v() != 256 ||
            hparams.f_norm_rms_eps != 1e-6f ||
            pi05_action_dim == 0 || pi05_action_horizon == 0 || pi05_max_token_len == 0) {
            throw std::runtime_error("invalid pi05 Gemma backbone or action configuration");
        }
        for (uint32_t il = 0; il < hparams.n_layer(); ++il) {
            if (hparams.n_head(il) != 8 || hparams.n_head_kv(il) != 1) {
                throw std::runtime_error("pi05 backbone and expert must share the attention head geometry");
            }
        }
    }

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

    if (!pi05_enabled) {
        return;
    }

    // OpenPI gemma_300m. The residual width and the flattened Q width differ.
    constexpr int64_t width = 1024;
    constexpr int64_t ff = 4096;
    constexpr int64_t head_dim = 256;
    constexpr int64_t q_width = 8 * head_dim;
    constexpr int64_t kv_width = head_dim;
    const auto linear = [&](llm_tensor id, int64_t in, int64_t out,
                            ggml_tensor *& w, ggml_tensor *& b, int layer = -1) {
        w = create_tensor(tn(id, "weight", layer), {in, out}, 0);
        b = create_tensor(tn(id, "bias", layer), {out}, 0);
        if (b->type != GGML_TYPE_F32) {
            throw std::runtime_error(std::string("pi05 bias must be F32: ") + b->name);
        }
    };

    pi05_layers.resize(n_layer);
    for (int i = 0; i < n_layer; ++i) {
        auto & layer = pi05_layers[i];
        layer.wq = create_tensor(tn(LLM_TENSOR_PI05_Q, "weight", i), {width, q_width}, 0);
        layer.wk = create_tensor(tn(LLM_TENSOR_PI05_K, "weight", i), {width, kv_width}, 0);
        layer.wv = create_tensor(tn(LLM_TENSOR_PI05_V, "weight", i), {width, kv_width}, 0);
        layer.wo = create_tensor(tn(LLM_TENSOR_PI05_O, "weight", i), {q_width, width}, 0);
        linear(LLM_TENSOR_PI05_ATTN_NORM, width, 3 * width, layer.attn_norm, layer.attn_norm_b, i);
        linear(LLM_TENSOR_PI05_FFN_NORM, width, 3 * width, layer.ffn_norm, layer.ffn_norm_b, i);
        layer.ffn_gate = create_tensor(tn(LLM_TENSOR_PI05_GATE, "weight", i), {width, ff}, 0);
        layer.ffn_up   = create_tensor(tn(LLM_TENSOR_PI05_UP, "weight", i), {width, ff}, 0);
        layer.ffn_down = create_tensor(tn(LLM_TENSOR_PI05_DOWN, "weight", i), {ff, width}, 0);
    }

    auto & action = pi05_weights;
    action.layers = pi05_layers.data();
    action.n_layers = pi05_layers.size();
    linear(LLM_TENSOR_PI05_FINAL_NORM, width, 3 * width, action.final_norm, action.final_norm_b);
    linear(LLM_TENSOR_PI05_IN, pi05_action_dim, width, action.in_proj, action.in_proj_b);
    linear(LLM_TENSOR_PI05_TIME_IN, width, width, action.time_mlp_in, action.time_mlp_in_b);
    linear(LLM_TENSOR_PI05_TIME_OUT, width, width, action.time_mlp_out, action.time_mlp_out_b);
    linear(LLM_TENSOR_PI05_OUT, width, pi05_action_dim, action.out_proj, action.out_proj_b);
}

std::unique_ptr<llm_graph_context> llama_model_gemma::build_arch_graph(const llm_graph_params & params) const {
    return std::make_unique<graph>(params);
}

ggml_cgraph * llama_model_gemma::build_action_graph(const llm_graph_params & params, pi05_action & action) const {
    GGML_ASSERT(params.model == this);
    graph decoder(params, &action);
    return params.res->get_gf();
}

llama_model_gemma::graph::graph(const llm_graph_params & params, pi05_action * action) : llm_graph_context(params) {
    const int64_t n_embd_head = hparams.n_embd_head_v();

    ggml_tensor * cur;
    ggml_tensor * inpL;

    // Prefix prefill uses a single non-causal batch of image rows and text IDs.
    const bool prefix_prefill = !action && !cparams.causal_attn;
    if (action) {
        GGML_ASSERT(action->layers && action->n_layers == size_t(n_layer) && action->out_proj);
        GGML_ASSERT(n_tokens > 0 && ubatch.n_seqs_unq == 1);
        GGML_ASSERT(hparams.f_norm_rms_eps == 1e-6f);
        const int64_t width = action->out_proj->ne[0];
        if (action->in_proj) {
            const int64_t action_dim = action->in_proj->ne[0];
            GGML_ASSERT(width > 0 && width % 2 == 0 && action->n_prefix_slots > 0);
            GGML_ASSERT(action->out_proj->ne[1] == action_dim);
            const auto linear = [&](ggml_tensor * x, ggml_tensor * weight, ggml_tensor * bias) {
                GGML_ASSERT(weight && bias && weight->ne[0] == x->ne[0] &&
                            weight->ne[1] == width && bias->ne[0] == width);
                return ggml_add(ctx0, build_lora_mm(weight, x), bias);
            };

            action->noisy_actions = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, action_dim, n_tokens);
            action->denoise_time = ggml_new_tensor_1d(ctx0, GGML_TYPE_F32, 1);
            ggml_set_input(action->noisy_actions);
            ggml_set_input(action->denoise_time);

            action->suffix_embeddings = linear(action->noisy_actions, action->in_proj, action->in_proj_b);
            const int64_t half = width / 2;
            auto * indices = ggml_arange(ctx0, 0.0f, float(half), 1.0f);
            auto * inv_period = ggml_exp(ctx0, ggml_scale(ctx0, indices,
                    -logf(4.0f / 0.004f) / float(half > 1 ? half - 1 : 1)));
            auto * angles = ggml_scale(ctx0, ggml_mul(ctx0, inv_period, action->denoise_time),
                    6.283185307179586f / 0.004f);
            auto * time = ggml_concat(ctx0, ggml_sin(ctx0, angles), ggml_cos(ctx0, angles), 0);
            time = ggml_silu(ctx0, linear(time, action->time_mlp_in, action->time_mlp_in_b));
            time = ggml_silu(ctx0, linear(time, action->time_mlp_out, action->time_mlp_out_b));
            action->adarms_cond = time;
            cb(action->adarms_cond, "after_time_mlp", -1);

        } else {
            action->noisy_actions = nullptr;
            action->denoise_time = nullptr;
            action->suffix_embeddings = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, width, n_tokens);
            action->adarms_cond = ggml_new_tensor_1d(ctx0, GGML_TYPE_F32, width);
            ggml_set_input(action->suffix_embeddings);
            ggml_set_input(action->adarms_cond);
        }
        action->suffix_attn_mask = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32,
                int64_t(action->n_prefix_slots) + n_tokens, n_tokens);
        ggml_set_input(action->suffix_attn_mask);
        inpL = action->suffix_embeddings;
        cb(inpL, "after_action_in_proj", -1);
    } else {
        const float embd_scale = sqrtf(n_embd);
        inpL = build_inp_embd(model.tok_embd, embd_scale, prefix_prefill ? 1.0f : embd_scale);
        cb(inpL, "inp_scaled", -1);
    }

    ggml_tensor * inp_pos = build_inp_pos();
    auto * inp_attn = action ? build_attn_inp_kv(action->suffix_attn_mask, action->n_prefix_slots) : build_attn_inp_kv();
    inp_attn->trace_prefix_kv = prefix_prefill;

    ggml_tensor * inp_out_ids = action ? nullptr : build_inp_out_ids();

    auto adaptive_norm = [&](ggml_tensor * x, ggml_tensor * weight, ggml_tensor * bias,
                             ggml_tensor ** gate, int il) {
        const int64_t width = x->ne[0];
        GGML_ASSERT(weight && bias && weight->ne[0] == width && weight->ne[1] == 3 * width &&
                    bias->ne[0] == 3 * width);
        auto * modulation = ggml_add(ctx0, build_lora_mm(weight, action->adarms_cond), bias);
        const size_t stride = ggml_row_size(modulation->type, width);
        auto * scale = ggml_view_1d(ctx0, modulation, width, 0);
        auto * shift = ggml_view_1d(ctx0, modulation, width, stride);
        if (gate) {
            *gate = ggml_view_1d(ctx0, modulation, width, 2 * stride);
        }
        auto * norm = build_norm(x, nullptr, nullptr, LLM_NORM_RMS, il);
        norm = ggml_add(ctx0, ggml_mul(ctx0, norm, ggml_scale_bias(ctx0, scale, 1.0f, 1.0f)), shift);
        cb(norm, "after_adarms_norm", il);
        return norm;
    };

    for (int il = 0; il < n_layer; ++il) {
        const auto & layer = action ? action->layers[il] : model.layers[il];
        ggml_tensor * gate = nullptr;
        cur = action ? adaptive_norm(inpL, layer.attn_norm, layer.attn_norm_b, &gate, il) :
                       build_norm(inpL, layer.attn_norm, nullptr, LLM_NORM_RMS, il);
        cb(cur, "attn_norm", il);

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

            cur = build_attn(inp_attn,
                    layer.wo, nullptr, layer.wo_s,
                    Qcur, Kcur, Vcur, nullptr, nullptr, nullptr, 1.0f, il);
        }
        if (il == n_layer - 1 && inp_out_ids) {
            cur  = ggml_get_rows(ctx0,  cur, inp_out_ids);
            inpL = ggml_get_rows(ctx0, inpL, inp_out_ids);
        }
        if (action) {
            cb(cur, "after_suffix_attn", il);
            cur = ggml_mul(ctx0, cur, gate);
        }
        ggml_tensor * sa_out = ggml_add(ctx0, cur, inpL);
        cb(sa_out, "sa_out", il);

        cur = action ? adaptive_norm(sa_out, layer.ffn_norm, layer.ffn_norm_b, &gate, il) :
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
        if (action) {
            cur = ggml_mul(ctx0, cur, gate);
        }
        cur = ggml_add(ctx0, cur, sa_out);

        if (action) {
            cb(cur, "after_gated_residual", il);
        } else {
            cur = build_cvec(cur, il);
        }
        cb(cur, "l_out", il);

        // input for next layer
        inpL = cur;
    }
    cur = inpL;

    if (action) {
        // Gemma returns only the normalized tensor from its final RMSNorm.
        cur = adaptive_norm(cur, action->final_norm, action->final_norm_b, nullptr, -1);
        cur = build_lora_mm(action->out_proj, cur);
        GGML_ASSERT(action->out_proj_b);
        cur = ggml_add(ctx0, cur, action->out_proj_b);
        action->action_output = ggml_cast(ctx0, cur, GGML_TYPE_F32);
        cb(action->action_output, "action_output", -1);
        ggml_set_output(action->action_output);
        ggml_build_forward_expand(gf, action->action_output);
        return;
    }

    cur = build_norm(cur,
            model.output_norm, NULL,
            LLM_NORM_RMS, -1);

    cb(cur, "result_norm", -1);
    res->t_embd = cur;

    // lm_head
    cur = build_lora_mm(model.output, cur, model.output_s);

    cb(cur, "result_output", -1);
    res->t_logits = cur;
}
