#include "models.h"

void llama_model_gemma::load_arch_hparams(llama_model_loader & ml) {
    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, hparams.f_norm_rms_eps);

    switch (hparams.n_layer()) {
        case 18: type = LLM_TYPE_2B; break;
        case 28: type = LLM_TYPE_7B; break;
        default: type = LLM_TYPE_UNKNOWN;
   }
}

void llama_model_gemma::load_arch_tensors(llama_model_loader & ml) {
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

    load_action_expert(ml);
}

std::unique_ptr<llm_graph_context> llama_model_gemma::build_arch_graph(const llm_graph_params & params) const {
    return std::make_unique<graph>(params);
}

llama_model_gemma::graph::graph(const llm_graph_params & params) : llm_graph_context(params) {
    if (params.gemma_denoise) {
        const auto & action = static_cast<const llama_model_gemma &>(model).action;
        auto * cur = build_gemma_action_decoder(action, *params.gemma_denoise);
        res->t_embd = cur;
        ggml_build_forward_expand(gf, cur);
        return;
    }
    if (params.gemma_prefix_mask) {
        auto * mask = build_inp_gemma_prefix_mask(params.gemma_prefix_mask);
        llm_graph_gemma_stage stage{mask, nullptr, nullptr, params.gemma_prefix_kv};
        auto * cur = build_gemma_backbone(model.layers, nullptr, build_inp_pos(), model.output_norm, nullptr, &stage);
        res->t_embd = cur;
        ggml_build_forward_expand(gf, cur);
        return;
    }

    auto * inp = build_inp_embd(model.tok_embd);
    inp = ggml_scale(ctx0, inp, sqrtf(n_embd));
    cb(inp, "inp_scaled", -1);

    auto * pos = build_inp_pos();
    auto * cur = build_gemma_backbone(model.layers, inp, pos, model.output_norm, nullptr);
    res->t_embd = cur;

    cur = build_lora_mm(model.output, cur, model.output_s);
    cb(cur, "result_output", -1);
    res->t_logits = cur;
}

ggml_tensor * llama_model_gemma::graph::build_gemma_action_decoder(
        const action_expert & action, const llm_graph_gemma_denoise & step) const {
    if (action.layers.empty() || !step.prefix_kv || step.prefix_kv->size() < action.layers.size() ||
            action.layers.size() > size_t(n_layer)) {
        throw std::runtime_error("Gemma denoise requires action weights and language prefix K/V for every action layer");
    }

    auto * noisy = build_inp_gemma_host_tensor(step.noisy_actions);
    auto * time = build_inp_gemma_host_tensor(step.timestep);
    auto * mask = build_inp_gemma_host_tensor(step.mask);
    const int64_t batch = noisy->ne[2];
    const int64_t horizon = noisy->ne[1];
    GGML_ASSERT(noisy->type == GGML_TYPE_F32 && noisy->ne[0] == action.action_dim && noisy->ne[3] == 1 &&
            horizon * batch == n_tokens && mask->ne[3] == batch);

    const auto project = [&](const action_expert::linear & linear, ggml_tensor * x) {
        return ggml_add(ctx0, build_lora_mm(linear.weight, x), ggml_cast(ctx0, linear.bias, GGML_TYPE_F32));
    };
    auto * inp = project(action.in_proj, noisy);
    gemma_action_checkpoint(inp, "after_action_in_proj");

    auto * cond = build_gemma_time_cond(time, batch,
            action.time_mlp_in.weight, action.time_mlp_in.bias, action.time_mlp_out.weight, action.time_mlp_out.bias);
    std::vector<llm_graph_gemma_kv> prefix_kv;
    prefix_kv.reserve(action.layers.size());
    for (size_t il = 0; il < action.layers.size(); ++il) {
        const auto & layer = (*step.prefix_kv)[il];
        prefix_kv.push_back({build_inp_gemma_host_tensor(layer.k), build_inp_gemma_host_tensor(layer.v)});
    }
    llm_graph_gemma_stage stage{mask, cond, &prefix_kv, nullptr};
    auto * cur = build_gemma_backbone(action.layers, inp, build_inp_pos(),
            action.final_norm.weight, action.final_norm.bias, &stage);
    cur = project(action.out_proj, cur);
    gemma_action_checkpoint(cur, "after_action_out_proj");
    return cur;
}

ggml_tensor * llm_graph_context::build_gemma_backbone(
        const std::vector<llama_layer> & layers,
        ggml_tensor * inp,
        ggml_tensor * pos,
        ggml_tensor * final_norm,
        ggml_tensor * final_norm_b,
        const llm_graph_gemma_stage * stage) const {
    const int64_t head_dim = hparams.n_embd_head_v();
    const float attn_scale = 1.0f / sqrtf(float(head_dim));
    const bool denoise = stage && stage->cond;
    int64_t batch = 1;
    int64_t n_query = n_tokens;
    ggml_tensor * mask = nullptr;
    const int layer_count = denoise ? int(layers.size()) : n_layer;
    GGML_ASSERT(layer_count > 0 && layers.size() >= size_t(layer_count));

    if (stage) {
        mask = stage->mask;
        GGML_ASSERT(mask && mask->type == GGML_TYPE_F32 && mask->ne[2] == 1);
        batch = mask->ne[3];
        GGML_ASSERT(n_tokens % batch == 0);
        n_query = n_tokens / batch;

        if (denoise) {
            GGML_ASSERT(inp && inp->type == GGML_TYPE_F32 && inp->ne[1] == n_query &&
                    inp->ne[2] == batch && inp->ne[3] == 1);
            GGML_ASSERT(stage->cond->type == GGML_TYPE_F32 &&
                    stage->cond->ne[0] == inp->ne[0] && stage->cond->ne[1] == batch &&
                    stage->cond->ne[2] == 1 && stage->cond->ne[3] == 1);
            GGML_ASSERT(stage->prefix_kv && stage->prefix_kv->size() >= size_t(layer_count) && !stage->prefill_kv);
            const int64_t n_prefix = mask->ne[0] - n_query;
            GGML_ASSERT(n_prefix > 0);
            if (mask->ne[1] == mask->ne[0]) {
                mask = ggml_view_4d(ctx0, mask, mask->ne[0], n_query, 1, batch,
                        mask->nb[1], mask->nb[2], mask->nb[3], n_prefix * mask->nb[1]);
            }
            inp = ggml_reshape_2d(ctx0, ggml_cont(ctx0, inp), inp->ne[0], n_tokens);
        } else {
            GGML_ASSERT(!inp && stage->prefill_kv && !stage->prefix_kv && mask->ne[0] == n_query);
            stage->prefill_kv->resize(n_layer);
            inp = build_inp_embd(model.tok_embd, sqrtf(n_embd));
            cb(inp, "after_embd_scale_token_rows_only", -1);
        }
        GGML_ASSERT(mask->ne[1] == n_query);
        if (cparams.flash_attn) {
            // Keep fully masked padding queries finite when the reference F32 sentinel is cast.
            if (!denoise) {
                mask = ggml_clamp(ctx0, mask, -65504.0f, 0.0f);
            }
            mask = ggml_cast(ctx0, mask, GGML_TYPE_F16);
        } else if (!ggml_is_contiguous(mask)) {
            mask = ggml_cont(ctx0, mask);
        }
    }

    auto * inp_attn = stage ? nullptr : build_attn_inp_kv();
    auto * out_ids  = stage ? nullptr : build_inp_out_ids();
    const int64_t width = inp->ne[0];

    auto norm = [&](ggml_tensor * x, ggml_tensor * weight, ggml_tensor * bias, int il,
                    ggml_tensor ** gate) -> ggml_tensor * {
        if (!denoise) {
            return build_norm(x, weight, nullptr, LLM_NORM_RMS, il);
        }
        return build_gemma_adarms_norm(x, weight, bias, stage->cond, gate, il);
    };

    auto residual = [&](ggml_tensor * x, ggml_tensor * update, ggml_tensor * gate) {
        if (gate) {
            update = ggml_reshape_3d(ctx0, update, width, n_query, batch);
            update = ggml_reshape_2d(ctx0, ggml_mul(ctx0, update, gate), width, n_tokens);
        }
        return ggml_add(ctx0, x, update);
    };

    for (int il = 0; il < layer_count; ++il) {
        const auto & layer = layers[il];
        ggml_tensor * gate = nullptr;
        auto * cur = norm(inp, layer.attn_norm, layer.attn_norm_b, il, &gate);
        cb(cur, denoise ? "after_pre_attn_adarms_norm" : "attn_norm", il);

        if (denoise) {
            gemma_action_checkpoint(cur, "after_adarms_modulation_attn", il);
        }
        const int64_t query_heads = denoise ? layer.wq->ne[1] / head_dim : n_head;
        auto [q, k, v] = build_qkv(layer, cur, head_dim, query_heads, n_head_kv, il);
        q = build_rope(q, pos, il);
        k = build_rope(k, pos, il);
        cb(q, "Qcur", il);
        cb(k, "Kcur", il);
        cb(v, "Vcur", il);

        if (stage) {
            k = ggml_cont(ctx0, k);
            v = ggml_cont(ctx0, v);
            if (!denoise) {
                ggml_set_output(k);
                ggml_set_output(v);
            }
            k = ggml_reshape_4d(ctx0, k, head_dim, n_head_kv, n_query, batch);
            v = ggml_reshape_4d(ctx0, v, head_dim, n_head_kv, n_query, batch);
            if (denoise) {
                const auto & prefix = (*stage->prefix_kv)[il];
                const int64_t n_prefix = mask->ne[0] - n_query;
                for (const auto * cached : {prefix.k, prefix.v}) {
                    GGML_ASSERT(cached && cached->ne[0] == head_dim && cached->ne[1] == n_head_kv &&
                            cached->ne[2] == n_prefix && cached->ne[3] == batch);
                }
                k = ggml_concat(ctx0, ggml_cast(ctx0, prefix.k, k->type), k, 2);
                v = ggml_concat(ctx0, ggml_cast(ctx0, prefix.v, v->type), v, 2);
            } else {
                (*stage->prefill_kv)[il] = {k, v};
            }
            cur = build_attn_mha(q, k, v, nullptr, mask, nullptr, nullptr, nullptr, 0, attn_scale, il);
            cur = build_lora_mm(layer.wo, cur, layer.wo_s);
        } else {
            q = ggml_scale(ctx0, q, attn_scale);
            cb(q, "Qcur_scaled", il);
            cur = build_attn(inp_attn, layer.wo, nullptr, layer.wo_s,
                    q, k, v, nullptr, nullptr, nullptr, 1.0f, il);
        }

        if (il == n_layer - 1 && out_ids) {
            cur = ggml_get_rows(ctx0, cur, out_ids);
            inp = ggml_get_rows(ctx0, inp, out_ids);
        }
        auto * sa_out = residual(inp, cur, gate);
        if (denoise) {
            gemma_action_checkpoint(sa_out, "after_gated_residual_attn", il);
        } else {
            cb(sa_out, "sa_out", il);
        }

        cur = norm(sa_out, layer.ffn_norm, layer.ffn_norm_b, il, &gate);
        cb(cur, "ffn_norm", il);
        if (denoise) {
            gemma_action_checkpoint(cur, "after_adarms_modulation_ffn", il);
        }
        cur = build_ffn(cur,
                layer.ffn_up,   nullptr, nullptr,
                layer.ffn_gate, nullptr, nullptr,
                layer.ffn_down, nullptr, nullptr,
                nullptr,
                LLM_FFN_GELU, LLM_FFN_PAR, il);
        cb(cur, "ffn_out", il);
        cur = residual(sa_out, cur, gate);
        if (denoise) {
            gemma_action_checkpoint(cur, "after_gated_residual_ffn", il);
        }
        inp = stage ? cur : build_cvec(cur, il);
        cb(inp, "l_out", il);
    }

    auto * cur = norm(inp, final_norm, final_norm_b, -1, nullptr);
    if (stage) {
        cur = ggml_reshape_3d(ctx0, cur, width, n_query, batch);
    }
    if (denoise) {
        gemma_action_checkpoint(cur, "after_action_expert_final_norm");
    } else {
        cb(cur, "result_norm", -1);
    }
    return cur;
}
