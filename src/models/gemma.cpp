#include "models.h"

#include "llama-kv-cache.h"

#include <limits>

static ggml_tensor * gemma_action_dense(
        const llm_graph_context & graph, const llama_model_gemma::action_dense & weights, ggml_tensor * x) {
    GGML_ASSERT(weights.weight && weights.bias);
    GGML_ASSERT(weights.weight->ne[0] == x->ne[0] &&
            weights.weight->ne[2] == 1 && weights.weight->ne[3] == 1);
    GGML_ASSERT(weights.bias->ne[0] == weights.weight->ne[1] &&
            weights.bias->ne[1] == 1 && weights.bias->ne[2] == 1 && weights.bias->ne[3] == 1);
    return ggml_add(graph.ctx0, graph.build_lora_mm(weights.weight, x), weights.bias);
}

llama_model_gemma::action_connection llama_model_gemma::build_action_connection(
        const llm_graph_context & graph,
        ggml_tensor * noisy_actions,
        ggml_tensor * time,
        ggml_tensor * prefix_mask,
        const action_connection_weights & weights) {
    auto * ctx = graph.ctx0;
    const int64_t tokens = noisy_actions->ne[1];
    GGML_ASSERT(tokens > 0 && tokens == graph.n_tokens && graph.ubatch.n_seqs_unq == 1);
    GGML_ASSERT(!graph.cparams.training && !graph.cparams.causal_attn);
    GGML_ASSERT(noisy_actions->type == GGML_TYPE_F32 &&
            noisy_actions->ne[2] == 1 && noisy_actions->ne[3] == 1);
    GGML_ASSERT(time->type == GGML_TYPE_F32 && time->ne[0] == 1 &&
            time->ne[1] == 1 && time->ne[2] == 1 && time->ne[3] == 1);

    auto * suffix = gemma_action_dense(graph, weights.action_in, noisy_actions);
    graph.cb(suffix, "after_action_in_proj", -1);
    const int64_t width = suffix->ne[0];
    GGML_ASSERT(width >= 2 && width % 2 == 0);
    GGML_ASSERT(weights.time_in.weight && weights.time_in.weight->ne[1] == width &&
            weights.time_out.weight && weights.time_out.weight->ne[1] == width);

    // The periods run geometrically from 0.004 to 4.0, endpoints included.
    const int64_t half = width / 2;
    constexpr float min_period = 0.004f;
    constexpr float max_period = 4.0f;
    constexpr float tau = 6.2831853071795864769f;
    auto * index = ggml_arange(ctx, 0.0f, float(half), 1.0f);
    const float log_step = -logf(max_period / min_period) / float(half > 1 ? half - 1 : 1);
    auto * frequency = ggml_scale(ctx, ggml_exp(ctx, ggml_scale(ctx, index, log_step)), tau / min_period);
    auto * phase = ggml_mul(ctx, frequency, time);
    auto * condition = ggml_concat(ctx, ggml_sin(ctx, phase), ggml_cos(ctx, phase), 0);
    condition = ggml_silu(ctx, gemma_action_dense(graph, weights.time_in, condition));
    condition = ggml_silu(ctx, gemma_action_dense(graph, weights.time_out, condition));
    graph.cb(condition, "after_time_mlp", -1);

    // Every action token belongs to the same attention block.
    auto * mask = ggml_fill(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, tokens, tokens), 0.0f);
    if (prefix_mask) {
        GGML_ASSERT(prefix_mask->type == GGML_TYPE_F32 && prefix_mask->ne[0] > 0 &&
                prefix_mask->ne[1] == 1 && prefix_mask->ne[2] == 1 && prefix_mask->ne[3] == 1);
        auto * prefix_rows = ggml_repeat_4d(ctx, prefix_mask, prefix_mask->ne[0], tokens, 1, 1);
        mask = ggml_concat(ctx, prefix_rows, mask, 0);
    }
    return {suffix, condition, mask};
}

ggml_tensor * llama_model_gemma::build_action_suffix(
        const llm_graph_context & graph,
        ggml_tensor * suffix,
        ggml_tensor * condition,
        ggml_tensor * positions,
        ggml_tensor * mask,
        const std::vector<action_layer> & layers,
        const action_dense & final_modulation,
        const action_dense & output) {
    auto * ctx = graph.ctx0;
    const int64_t width = suffix->ne[0];
    const int64_t tokens = suffix->ne[1];
    GGML_ASSERT(!graph.cparams.training && !graph.cparams.causal_attn);
    GGML_ASSERT(graph.ubatch.n_seqs_unq == 1 && tokens == graph.n_tokens);
    GGML_ASSERT(suffix->type == GGML_TYPE_F32 && suffix->ne[2] == 1 && suffix->ne[3] == 1);
    GGML_ASSERT(condition->type == GGML_TYPE_F32 && condition->ne[0] == width &&
            condition->ne[1] == 1 && condition->ne[2] == 1 && condition->ne[3] == 1);
    GGML_ASSERT(mask->type == GGML_TYPE_F32 && mask->ne[0] >= tokens &&
            mask->ne[1] == tokens && mask->ne[2] == 1 && mask->ne[3] == 1);
    GGML_ASSERT(layers.size() == size_t(graph.n_layer) && graph.norm_rms_eps == 1e-6f);

    auto * attn = graph.build_attn_inp_kv();
    const auto * cache = attn->mctx;
    auto * cache_mask = attn->self_attn_mask.raw;
    GGML_ASSERT(!attn->self_attn_mask.rows && mask->ne[0] <= cache_mask->ne[0]);
    GGML_ASSERT(cache->has_compact_suffix(mask->ne[0] - tokens, tokens));

    // The caller's mask covers logical slots only. Exclude every padded cache slot.
    const int64_t padding = cache_mask->ne[0] - mask->ne[0];
    if (mask->type != cache_mask->type) {
        mask = ggml_cast(ctx, mask, cache_mask->type);
    }
    if (padding > 0) {
        // ggml_fill requires contiguous storage, including when there is more than one query.
        auto * tail = ggml_new_tensor_2d(ctx, cache_mask->type, padding, tokens);
        tail = ggml_fill(ctx, tail, -std::numeric_limits<float>::infinity());
        mask = ggml_concat(ctx, mask, tail, 0);
    }
    auto normalize = [&](ggml_tensor * x, const action_dense & weights, int il) {
        GGML_ASSERT(weights.weight->ne[1] == 3 * width && weights.bias->ne[0] == 3 * width);
        auto * modulation = gemma_action_dense(graph, weights, condition);
        const size_t stride = width * ggml_element_size(modulation);
        auto * scale = ggml_view_1d(ctx, modulation, width, 0);
        auto * shift = ggml_view_1d(ctx, modulation, width, stride);
        auto * gate  = ggml_view_1d(ctx, modulation, width, 2 * stride);
        auto * norm = graph.build_norm(x, nullptr, nullptr, LLM_NORM_RMS, il);
        norm = ggml_add(ctx, ggml_mul(ctx, norm, ggml_scale_bias(ctx, scale, 1.0f, 1.0f)), shift);
        graph.cb(norm, "after_adarms_norm", il);
        return std::make_pair(norm, gate);
    };

    auto * cur = suffix;
    for (int il = 0; il < graph.n_layer; ++il) {
        const auto & layer = layers[il];
        const auto & w = layer.projections;
        auto [pre_attn, attn_gate] = normalize(cur, layer.attn_modulation, il);
        const int64_t head_dim = graph.hparams.n_embd_head_k(il);
        auto [q, k, v] = graph.build_qkv(w, pre_attn, head_dim,
                graph.hparams.n_head(il), graph.hparams.n_head_kv(il), il);
        q = ggml_scale(ctx, graph.build_rope(q, positions, il), 1.0f / sqrtf(float(head_dim)));
        k = graph.build_rope(k, positions, il);
        auto * delta = graph.build_attn(attn, w.wo, nullptr, w.wo_s,
                q, k, v, nullptr, nullptr, nullptr, 1.0f, il, false, mask);
        graph.cb(delta, "after_suffix_attn", il);
        cur = ggml_add(ctx, cur, ggml_mul(ctx, delta, attn_gate));
        graph.cb(cur, "after_gated_residual", il);

        auto [pre_ffn, ffn_gate] = normalize(cur, layer.ffn_modulation, il);
        delta = graph.build_ffn(pre_ffn, w.ffn_up, nullptr, nullptr,
                w.ffn_gate, nullptr, nullptr, w.ffn_down, nullptr, nullptr,
                nullptr, LLM_FFN_GELU, LLM_FFN_PAR, il);
        cur = ggml_add(ctx, cur, ggml_mul(ctx, delta, ffn_gate));
        graph.cb(cur, "after_gated_residual", il);
    }

    cur = gemma_action_dense(graph, output, normalize(cur, final_modulation, -1).first);
    graph.cb(cur, "action_output", -1);
    return cur;
}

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

llama_model_gemma::graph::graph(const llm_graph_params & params) : llm_graph_context(params) {
    const int64_t n_embd_head = hparams.n_embd_head_v();

    ggml_tensor * cur;
    ggml_tensor * inpL;

    inpL = build_inp_embd(model.tok_embd, sqrtf(n_embd));
    cb(inpL, "inp_scaled", -1);

    // inp_pos - contains the positions
    ggml_tensor * inp_pos = build_inp_pos();

    auto * inp_attn = build_attn_inp_kv();

    ggml_tensor * inp_out_ids = build_inp_out_ids();

    for (int il = 0; il < n_layer; ++il) {
        // norm
        cur = build_norm(inpL,
                model.layers[il].attn_norm, NULL,
                LLM_NORM_RMS, il);
        cb(cur, "attn_norm", il);

        // self-attention
        {
            // compute Q and K and RoPE them
            auto [Qcur, Kcur, Vcur] = build_qkv(model.layers[il], cur,
                    n_embd_head, n_head, n_head_kv, il);

            Qcur = build_rope(Qcur, inp_pos, il);
            Kcur = build_rope(Kcur, inp_pos, il);

            cb(Qcur, "Qcur", il);
            cb(Kcur, "Kcur", il);
            cb(Vcur, "Vcur", il);

            Qcur = ggml_scale(ctx0, Qcur, 1.0f / sqrtf(float(n_embd_head)));
            cb(Qcur, "Qcur_scaled", il);

            cur = build_attn(inp_attn,
                    model.layers[il].wo, NULL, model.layers[il].wo_s,
                    Qcur, Kcur, Vcur, nullptr, nullptr, nullptr, 1.0f, il, !cparams.causal_attn);
        }
        if (il == n_layer - 1 && inp_out_ids) {
            cur  = ggml_get_rows(ctx0,  cur, inp_out_ids);
            inpL = ggml_get_rows(ctx0, inpL, inp_out_ids);
        }
        ggml_tensor * sa_out = ggml_add(ctx0, cur, inpL);
        cb(sa_out, "sa_out", il);

        cur = build_norm(sa_out,
                model.layers[il].ffn_norm, NULL,
                LLM_NORM_RMS, il);
        cb(cur, "ffn_norm", il);

        // feed-forward network
        {
            cur = build_ffn(cur,
                    model.layers[il].ffn_up,   NULL, NULL,
                    model.layers[il].ffn_gate, NULL, NULL,
                    model.layers[il].ffn_down, NULL, NULL,
                    NULL,
                    LLM_FFN_GELU, LLM_FFN_PAR, il);
            cb(cur, "ffn_out", il);
        }
        cur = ggml_add(ctx0, cur, sa_out);

        cur = build_cvec(cur, il);
        cb(cur, "l_out", il);

        // input for next layer
        inpL = cur;
    }
    cur = inpL;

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
