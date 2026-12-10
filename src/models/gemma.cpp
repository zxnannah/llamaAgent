#include "models.h"

#include "ggml-cpp.h"
#include "llama-impl.h"

#include <algorithm>
#include <random>
#include <stdexcept>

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

    inpL = build_inp_embd(model.tok_embd);

    inpL = ggml_scale(ctx0, inpL, sqrtf(n_embd));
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
                    Qcur, Kcur, Vcur, nullptr, nullptr, nullptr, 1.0f, il);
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

static ggml_tensor * pi05_round(ggml_context * ctx, ggml_tensor * x, ggml_type embed_type) {
    if (x->type == embed_type) {
        return embed_type == GGML_TYPE_F32 ? x : ggml_cast(ctx, x, GGML_TYPE_F32);
    }
    return embed_type == GGML_TYPE_F32 ? ggml_cast(ctx, x, GGML_TYPE_F32) :
           ggml_cast(ctx, ggml_cast(ctx, x, embed_type), GGML_TYPE_F32);
}

static ggml_tensor * pi05_attention(
        ggml_context * ctx, ggml_tensor * q, ggml_tensor * k, ggml_tensor * v,
        ggml_tensor * mask, ggml_type embed_type) {
    auto * keys = ggml_permute(ctx, k, 0, 2, 1, 3);
    auto * queries = ggml_permute(ctx, q, 0, 2, 1, 3);
    auto * logits = ggml_mul_mat(ctx, keys, queries);
    ggml_prec_set_acc(logits, GGML_PREC_F32);
    auto * probs = pi05_round(ctx, ggml_soft_max_ext(ctx, logits, mask, 1.0f, 0.0f), embed_type);
    auto * values = ggml_cont(ctx, ggml_permute(ctx, v, 1, 2, 0, 3));
    auto * encoded = pi05_round(ctx, ggml_mul_mat(ctx, values, probs), embed_type);
    return ggml_cont_2d(ctx, ggml_permute(ctx, encoded, 0, 2, 1, 3), q->ne[0] * q->ne[1], q->ne[2]);
}

llama_model_gemma::pi05_prefix_result llama_model_gemma::build_pi05_prefix(
        ggml_context * ctx, const std::vector<pi05_image_view> & views,
        ggml_tensor * prompt, ggml_tensor * prompt_valid, ggml_type embed_type) const {
    GGML_ASSERT(bool(prompt) == bool(prompt_valid));
    GGML_ASSERT(!views.empty() || prompt);

    ggml_tensor * images = nullptr;
    ggml_tensor * valid = nullptr;
    for (const auto & view : views) {
        auto * tokens = view.tokens;
        GGML_ASSERT(tokens && ggml_is_matrix(tokens) && tokens->ne[0] == hparams.n_embd && tokens->ne[1] > 0);
        GGML_ASSERT(tokens->type == GGML_TYPE_F32 || tokens->type == GGML_TYPE_BF16);
        GGML_ASSERT(view.valid && view.valid->type == GGML_TYPE_F32 && ggml_nelements(view.valid) == 1);

        if (tokens->type != GGML_TYPE_F32) {
            tokens = ggml_cast(ctx, tokens, GGML_TYPE_F32);
        }
        images = images ? ggml_concat(ctx, images, tokens, 1) : tokens;

        auto * patch_valid = ggml_repeat_4d(ctx, view.valid, tokens->ne[1], 1, 1, 1);
        valid = valid ? ggml_concat(ctx, valid, patch_valid, 0) : patch_valid;
    }

    if (prompt) {
        GGML_ASSERT(ggml_is_vector(prompt) && prompt->type == GGML_TYPE_I32 && prompt->ne[0] > 0);
        GGML_ASSERT(ggml_is_vector(prompt_valid) && prompt_valid->type == GGML_TYPE_F32 &&
                    prompt_valid->ne[0] == prompt->ne[0]);
        valid = valid ? ggml_concat(ctx, valid, prompt_valid, 0) : prompt_valid;
    }

    auto * positions = ggml_cast(ctx, ggml_scale_bias(ctx, ggml_cumsum(ctx, valid), 1.0f, -1.0f), GGML_TYPE_I32);
    return build_pi05_prefix(ctx, images, prompt, valid, positions, embed_type);
}

llama_model_gemma::pi05_prefix_result llama_model_gemma::build_pi05_prefix(
        ggml_context * ctx, ggml_tensor * images, ggml_tensor * prompt,
        ggml_tensor * valid, ggml_tensor * positions, ggml_type embed_type) const {
    const int64_t width = hparams.n_embd;
    const int64_t head_dim = hparams.n_embd_head_k();
    const int64_t heads = hparams.n_head();
    const int64_t kv_heads = hparams.n_head_kv();
    const int64_t tokens = (images ? images->ne[1] : 0) + (prompt ? prompt->ne[0] : 0);

    GGML_ASSERT(tokens > 0 && head_dim == hparams.n_embd_head_v());
    GGML_ASSERT(!images || (ggml_is_matrix(images) && images->ne[0] == width &&
                            (images->type == GGML_TYPE_F32 || images->type == GGML_TYPE_BF16)));
    GGML_ASSERT(!prompt || (ggml_is_vector(prompt) && prompt->type == GGML_TYPE_I32));
    GGML_ASSERT(ggml_is_vector(valid) && valid->type == GGML_TYPE_F32 && valid->ne[0] == tokens);
    GGML_ASSERT(ggml_is_vector(positions) && positions->type == GGML_TYPE_I32 && positions->ne[0] == tokens);
    GGML_ASSERT(embed_type == GGML_TYPE_F32 || embed_type == GGML_TYPE_BF16);

    const auto round_activation = [&](ggml_tensor * x) {
        return embed_type == GGML_TYPE_F32 ? x : ggml_cast(ctx, ggml_cast(ctx, x, embed_type), GGML_TYPE_F32);
    };
    const auto norm = [&](ggml_tensor * x, ggml_tensor * weight) {
        // Gemma GGUF stores the effective multiplier (1 + Flax scale).
        ggml_tensor * multiplier = weight->type == GGML_TYPE_F32 ? weight : ggml_cast(ctx, weight, GGML_TYPE_F32);
        return round_activation(ggml_mul(ctx, ggml_rms_norm(ctx, x, 1e-6f), multiplier));
    };
    const auto project = [&](ggml_tensor * weight, ggml_tensor * x) {
        return round_activation(ggml_mul_mat(ctx, weight, x));
    };
    const auto rope = [&](ggml_tensor * x) {
        return round_activation(ggml_rope_ext(ctx, x, positions, nullptr, head_dim,
                    GGML_ROPE_TYPE_NEOX, 0, 10000.0f, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f));
    };

    ggml_tensor * hidden = images;
    if (images && images->type != GGML_TYPE_F32) {
        hidden = ggml_cast(ctx, images, GGML_TYPE_F32);
    }
    if (prompt) {
        ggml_tensor * text = ggml_get_rows(ctx, tok_embd, prompt);
        float scale = sqrtf(float(width));
        if (tok_embd->type == GGML_TYPE_BF16) {
            scale = ggml_bf16_to_fp32(ggml_fp32_to_bf16(scale));
        } else if (tok_embd->type == GGML_TYPE_F16) {
            scale = ggml_fp16_to_fp32(ggml_fp32_to_fp16(scale));
        }
        text = ggml_scale(ctx, text, scale);
        if (tok_embd->type == GGML_TYPE_BF16 || tok_embd->type == GGML_TYPE_F16) {
            text = ggml_cast(ctx, ggml_cast(ctx, text, tok_embd->type), GGML_TYPE_F32);
        }
        hidden = hidden ? ggml_concat(ctx, hidden, text, 1) : text;
    }
    hidden = round_activation(hidden);

    // Both the query and key must be valid. A finite mask preserves the
    // uniform softmax row of an invalid query, including an all-padding prefix.
    constexpr float masked_logit = -2.3819763e38f;
    ggml_tensor * valid_column = ggml_reshape_2d(ctx, ggml_cont(ctx, valid), 1, tokens);
    ggml_tensor * valid_pairs = ggml_mul_mat(ctx, valid_column, valid_column);
    ggml_tensor * mask = ggml_scale_bias(ctx, valid_pairs, -masked_logit, masked_logit);

    pi05_prefix_result result;
    result.valid = valid;
    result.kv.reserve(hparams.n_layer());
    for (uint32_t il = 0; il < hparams.n_layer(); ++il) {
        const auto & layer = layers[il];
        ggml_tensor * cur = norm(hidden, layer.attn_norm);
        ggml_tensor * q;
        ggml_tensor * k;
        ggml_tensor * v;
        if (layer.wqkv) {
            ggml_tensor * qkv = project(layer.wqkv, cur);
            const size_t q_bytes = ggml_row_size(qkv->type, head_dim * heads);
            const size_t k_bytes = ggml_row_size(qkv->type, head_dim * kv_heads);
            const size_t head_bytes = ggml_row_size(qkv->type, head_dim);
            q = ggml_view_3d(ctx, qkv, head_dim, heads, tokens, head_bytes, qkv->nb[1], 0);
            k = ggml_view_3d(ctx, qkv, head_dim, kv_heads, tokens, head_bytes, qkv->nb[1], q_bytes);
            v = ggml_view_3d(ctx, qkv, head_dim, kv_heads, tokens, head_bytes, qkv->nb[1], q_bytes + k_bytes);
        } else {
            q = ggml_reshape_3d(ctx, project(layer.wq, cur), head_dim, heads, tokens);
            k = ggml_reshape_3d(ctx, project(layer.wk, cur), head_dim, kv_heads, tokens);
            v = ggml_reshape_3d(ctx, project(layer.wv, cur), head_dim, kv_heads, tokens);
        }
        q = round_activation(ggml_scale(ctx, rope(q), 1.0f / sqrtf(float(head_dim))));
        k = rope(k);
        v = ggml_cont(ctx, v);
        result.kv.push_back({k, v});

        cur = pi05_attention(ctx, q, k, v, mask, embed_type);
        hidden = round_activation(ggml_add(ctx, hidden, project(layer.wo, cur)));

        cur = norm(hidden, layer.ffn_norm);
        ggml_tensor * gate = round_activation(ggml_gelu(ctx, project(layer.ffn_gate, cur)));
        ggml_tensor * up = project(layer.ffn_up, cur);
        cur = round_activation(ggml_mul(ctx, gate, up));
        hidden = round_activation(ggml_add(ctx, hidden, project(layer.ffn_down, cur)));
    }

    result.hidden = norm(hidden, output_norm);
    return result;
}

ggml_tensor * llama_model_gemma::build_pi05_action(
        ggml_context * ctx, const pi05_prefix_result & prefix,
        ggml_tensor * tokens, ggml_tensor * time_cond,
        const std::vector<pi05_action_layer> & expert_layers,
        const pi05_adarms_weights & final_norm, ggml_type embed_type) const {
    GGML_ASSERT(embed_type == GGML_TYPE_F32 || embed_type == GGML_TYPE_BF16);
    GGML_ASSERT(tokens && ggml_is_matrix(tokens) && tokens->ne[0] > 0 && tokens->ne[1] > 0);
    const int64_t width = tokens->ne[0];
    const int64_t horizon = tokens->ne[1];
    const int64_t head_dim = hparams.n_embd_head_k();
    const int64_t heads = hparams.n_head();
    const int64_t kv_heads = hparams.n_head_kv();
    GGML_ASSERT(head_dim == hparams.n_embd_head_v());
    GGML_ASSERT(time_cond && ggml_is_vector(time_cond) && time_cond->ne[0] == width);
    GGML_ASSERT(prefix.valid && ggml_is_vector(prefix.valid) && prefix.valid->type == GGML_TYPE_F32);
    GGML_ASSERT(prefix.kv.size() == expert_layers.size() && expert_layers.size() == hparams.n_layer());
    const int64_t prefix_len = prefix.valid->ne[0];
    GGML_ASSERT(prefix_len > 0);

    const auto round = [&](ggml_tensor * x) {
        return pi05_round(ctx, x, embed_type);
    };
    const auto project = [&](ggml_tensor * weight, ggml_tensor * x) {
        GGML_ASSERT(weight && ggml_is_matrix(weight) && weight->ne[0] == x->ne[0]);
        return round(ggml_mul_mat(ctx, weight, x));
    };

    auto * cond = round(time_cond);
    const auto normalize = [&](ggml_tensor * x, const pi05_adarms_weights & weights) {
        GGML_ASSERT(weights.weight && weights.weight->ne[1] == 3 * width);
        GGML_ASSERT(weights.bias && ggml_is_vector(weights.bias) && weights.bias->ne[0] == 3 * width);
        auto * modulation = round(ggml_add(ctx, project(weights.weight, cond), round(weights.bias)));
        const size_t stride = ggml_row_size(modulation->type, width);
        auto * scale = ggml_view_1d(ctx, modulation, width, 0);
        auto * shift = ggml_view_1d(ctx, modulation, width, stride);
        auto * gate  = ggml_view_1d(ctx, modulation, width, 2 * stride);
        auto * multiplier = round(ggml_scale_bias(ctx, scale, 1.0f, 1.0f));
        auto * normed = ggml_rms_norm(ctx, x, 1e-6f);
        normed = round(ggml_add(ctx, ggml_mul(ctx, normed, multiplier), shift));
        return std::make_pair(normed, gate);
    };
    const auto residual = [&](ggml_tensor * x, ggml_tensor * update, ggml_tensor * gate) {
        return round(ggml_add(ctx, x, round(ggml_mul(ctx, update, gate))));
    };

    // A suffix position starts at the number of valid prefix tokens, whereas
    // KV concatenation retains every physical prefix slot.
    auto * offsets = ggml_arange(ctx, 0.0f, float(horizon), 1.0f);
    auto * positions = ggml_cast(ctx, ggml_add(ctx, offsets, ggml_sum(ctx, prefix.valid)), GGML_TYPE_I32);
    const auto rope = [&](ggml_tensor * x) {
        return round(ggml_rope_ext(ctx, x, positions, nullptr, head_dim,
                    GGML_ROPE_TYPE_NEOX, 0, 10000.0f, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f));
    };

    // Every action query sees all valid prefix keys and the entire suffix.
    constexpr float masked_logit = -2.3819763e38f;
    auto * prefix_mask = ggml_scale_bias(ctx, prefix.valid, -masked_logit, masked_logit);
    auto * key_mask = ggml_pad(ctx, prefix_mask, horizon, 0, 0, 0);
    auto * mask = ggml_repeat_4d(ctx, key_mask, prefix_len + horizon, horizon, 1, 1);

    auto * hidden = round(tokens);
    for (size_t il = 0; il < expert_layers.size(); ++il) {
        const auto & layer = expert_layers[il];
        const auto & cache = prefix.kv[il];
        for (auto * cached : {cache.k, cache.v}) {
            GGML_ASSERT(cached && cached->type == GGML_TYPE_F32 && cached->ne[0] == head_dim &&
                        cached->ne[1] == kv_heads && cached->ne[2] == prefix_len && cached->ne[3] == 1);
        }
        auto [cur, attn_gate] = normalize(hidden, layer.attn_norm);
        auto * q = ggml_reshape_3d(ctx, project(layer.q, cur), head_dim, heads, horizon);
        auto * k = ggml_reshape_3d(ctx, project(layer.k, cur), head_dim, kv_heads, horizon);
        auto * v = ggml_reshape_3d(ctx, project(layer.v, cur), head_dim, kv_heads, horizon);
        q = round(ggml_scale(ctx, rope(q), 1.0f / sqrtf(float(head_dim))));
        k = ggml_concat(ctx, cache.k, rope(k), 2);
        v = ggml_concat(ctx, cache.v, v, 2);
        cur = pi05_attention(ctx, q, k, v, mask, embed_type);
        hidden = residual(hidden, project(layer.out, cur), attn_gate);

        auto [ffn_input, ffn_gate] = normalize(hidden, layer.ffn_norm);
        auto * gate = round(ggml_gelu(ctx, project(layer.ffn_gate, ffn_input)));
        auto * up = project(layer.ffn_up, ffn_input);
        cur = round(ggml_mul(ctx, gate, up));
        hidden = residual(hidden, project(layer.ffn_down, cur), ffn_gate);
    }

    return normalize(hidden, final_norm).first;
}

ggml_tensor * llama_model_gemma::build_pi05_action_velocity(
        ggml_context * ctx, const pi05_prefix_result & prefix,
        ggml_tensor * tokens, ggml_tensor * time_cond,
        const std::vector<pi05_action_layer> & expert_layers,
        const pi05_adarms_weights & final_norm, ggml_tensor * output_weight,
        ggml_tensor * output_bias, ggml_type embed_type) const {
    GGML_ASSERT(tokens && output_weight && ggml_is_matrix(output_weight) &&
                output_weight->ne[0] == tokens->ne[0] && output_weight->type == GGML_TYPE_F32);
    GGML_ASSERT(output_bias && ggml_is_vector(output_bias) &&
                output_bias->ne[0] == output_weight->ne[1] && output_bias->type == GGML_TYPE_F32);

    auto * hidden = build_pi05_action(ctx, prefix, tokens, time_cond, expert_layers, final_norm, embed_type);
    // All suffix tokens are action tokens in pi05. NNX Linear promotes the
    // normalized suffix and the F32 projection parameters to F32.
    auto * velocity = ggml_mul_mat(ctx, output_weight, hidden);
    ggml_prec_set_acc(velocity, GGML_PREC_F32);
    return ggml_add(ctx, velocity, output_bias);
}

struct llama_pi05 {
    const llama_model_gemma * prefix;
    ggml_context_ptr weights;
    ggml_type embed_type;
    int32_t action_dim;
    int32_t horizon;
    int64_t width;
    llama_model_gemma::pi05_adarms_weights action_in;
    llama_model_gemma::pi05_adarms_weights time_in;
    llama_model_gemma::pi05_adarms_weights time_out;
    llama_model_gemma::pi05_adarms_weights action_out;
    llama_model_gemma::pi05_adarms_weights final_norm;
    std::vector<llama_model_gemma::pi05_action_layer> layers;
};

static bool pi05_host_weight(const ggml_tensor * tensor) {
    return tensor && tensor->data && tensor->buffer && ggml_backend_buffer_is_host(tensor->buffer);
}

llama_pi05 * llama_pi05_load(const llama_model * prefix_model, const char * expert_path) {
    const auto * prefix = dynamic_cast<const llama_model_gemma *>(prefix_model);
    if (!prefix || !expert_path) {
        return nullptr;
    }

    try {
        auto model = std::make_unique<llama_pi05>();
        model->prefix = prefix;
        ggml_context * weights = nullptr;
        const gguf_context_ptr file(gguf_init_from_file(expert_path, {false, &weights}));
        model->weights.reset(weights);
        if (!file || !weights) {
            return nullptr;
        }

        const auto u32 = [&](const char * key) {
            const auto id = gguf_find_key(file.get(), key);
            if (id < 0 || gguf_get_kv_type(file.get(), id) != GGUF_TYPE_UINT32) {
                throw std::runtime_error(std::string("missing uint32 metadata ") + key);
            }
            return gguf_get_val_u32(file.get(), id);
        };
        const auto depth = u32("gemma.block_count");
        const auto heads = u32("gemma.attention.head_count");
        const auto kv_heads = u32("gemma.attention.head_count_kv");
        const auto head_dim = u32("gemma.attention.key_length");
        const auto width = u32("gemma.embedding_length");
        const auto ffn = u32("gemma.feed_forward_length");
        const auto horizon = u32("pi05.action_horizon");
        const auto action_dim = u32("pi05.action_dim");
        const auto dtype_id = gguf_find_key(file.get(), "pi05.embedding_type");
        if (dtype_id < 0 || gguf_get_kv_type(file.get(), dtype_id) != GGUF_TYPE_STRING) {
            throw std::runtime_error("missing string metadata pi05.embedding_type");
        }
        const std::string dtype = gguf_get_val_str(file.get(), dtype_id);
        if (dtype != "f32" && dtype != "bf16") {
            throw std::runtime_error("invalid pi05.embedding_type");
        }
        const auto & hp = prefix->hparams;
        if (!depth || depth != hp.n_layer() || !kv_heads || !heads || heads % kv_heads ||
                !head_dim || head_dim % 2 || head_dim != hp.n_embd_head_k() ||
                head_dim != hp.n_embd_head_v() || !width || width % 2 || !ffn ||
                !horizon || horizon > INT32_MAX || !action_dim || action_dim > INT32_MAX) {
            throw std::runtime_error("incompatible pi0.5 prefix/action expert geometry");
        }
        if (!pi05_host_weight(prefix->tok_embd) || !pi05_host_weight(prefix->output_norm)) {
            throw std::runtime_error("pi0.5 requires host-resident Gemma prefix weights");
        }
        for (uint32_t i = 0; i < depth; ++i) {
            if (hp.n_head(i) != heads || hp.n_head_kv(i) != kv_heads) {
                throw std::runtime_error("pi0.5 prefix and action expert head counts differ");
            }
            const auto & layer = prefix->layers[i];
            if (!(layer.wqkv ? pi05_host_weight(layer.wqkv) :
                    pi05_host_weight(layer.wq) && pi05_host_weight(layer.wk) && pi05_host_weight(layer.wv))) {
                throw std::runtime_error("pi0.5 requires host-resident prefix QKV weights");
            }
            for (auto * weight : {layer.wo, layer.attn_norm, layer.ffn_norm,
                                  layer.ffn_gate, layer.ffn_up, layer.ffn_down}) {
                if (!pi05_host_weight(weight)) {
                    throw std::runtime_error("pi0.5 requires host-resident Gemma prefix weights");
                }
            }
        }

        model->embed_type = dtype == "bf16" ? GGML_TYPE_BF16 : GGML_TYPE_F32;
        model->action_dim = action_dim;
        model->horizon = horizon;
        model->width = width;

        const auto matrix = [&](const std::string & name, int64_t in, int64_t out, ggml_type type) {
            auto * tensor = ggml_get_tensor(weights, name.c_str());
            if (!tensor || !ggml_is_matrix(tensor) || tensor->ne[0] != in ||
                    tensor->ne[1] != out || tensor->type != type) {
                throw std::runtime_error("incompatible weight " + name);
            }
            return tensor;
        };
        const auto linear = [&](const std::string & name, int64_t in, int64_t out, ggml_type type) {
            auto * weight = matrix(name + ".weight", in, out, type);
            auto * bias = ggml_get_tensor(weights, (name + ".bias").c_str());
            // GGML canonicalizes [out] and [out, 1] to the same extents.
            if (!bias || !ggml_is_vector(bias) || bias->ne[0] != out ||
                    (bias->type != GGML_TYPE_F32 && bias->type != type)) {
                throw std::runtime_error("incompatible bias " + name + ".bias");
            }
            return llama_model_gemma::pi05_adarms_weights{weight, bias};
        };
        model->action_in = linear("action_in_proj", action_dim, width, GGML_TYPE_F32);
        model->time_in = linear("time_mlp_in", width, width, GGML_TYPE_F32);
        model->time_out = linear("time_mlp_out", width, width, GGML_TYPE_F32);
        model->action_out = linear("action_out_proj", width, action_dim, GGML_TYPE_F32);

        const int64_t q_width = int64_t(head_dim) * heads;
        const int64_t kv_width = int64_t(head_dim) * kv_heads;
        const auto expert_type = model->embed_type;
        model->final_norm = linear("output_norm", width, 3LL * width, expert_type);
        model->layers.reserve(depth);
        for (uint32_t i = 0; i < depth; ++i) {
            const auto name = "blk." + std::to_string(i) + ".";
            model->layers.push_back({
                linear(name + "attn_norm", width, 3LL * width, expert_type),
                matrix(name + "attn_q.weight", width, q_width, expert_type),
                matrix(name + "attn_k.weight", width, kv_width, expert_type),
                matrix(name + "attn_v.weight", width, kv_width, expert_type),
                matrix(name + "attn_output.weight", q_width, width, expert_type),
                linear(name + "ffn_norm", width, 3LL * width, expert_type),
                matrix(name + "ffn_gate.weight", width, ffn, expert_type),
                matrix(name + "ffn_up.weight", width, ffn, expert_type),
                matrix(name + "ffn_down.weight", ffn, width, expert_type),
            });
        }
        return model.release();
    } catch (const std::exception & e) {
        LLAMA_LOG_ERROR("%s: %s\n", __func__, e.what());
        return nullptr;
    }
}

void llama_pi05_free(llama_pi05 * model) {
    delete model;
}

int32_t llama_pi05_action_dim(const llama_pi05 * model) {
    return model ? model->action_dim : 0;
}

int32_t llama_pi05_action_horizon(const llama_pi05 * model) {
    return model ? model->horizon : 0;
}

static ggml_context_ptr pi05_graph_context(size_t nodes) {
    return ggml_context_ptr(ggml_init({
        nodes * ggml_tensor_overhead() + ggml_graph_overhead_custom(nodes, false), nullptr, true,
    }));
}

static ggml_tensor * pi05_linear_apply(ggml_context * ctx, const llama_model_gemma::pi05_adarms_weights & linear,
                                      ggml_tensor * input) {
    auto * out = ggml_mul_mat(ctx, linear.weight, input);
    ggml_prec_set_acc(out, GGML_PREC_F32);
    return ggml_add(ctx, out, linear.bias);
}

int32_t llama_pi05_sample(const llama_pi05 * model, const llama_pi05_input * input,
                          int32_t num_steps, uint32_t seed, const float * noise, float * actions) {
    if (!model || !input || !actions || num_steps <= 0 || !input->prefix_valid ||
            input->n_image_tokens < 0 || input->n_prompt_tokens < 0 ||
            (input->n_image_tokens && !input->image_embeddings) ||
            (input->n_prompt_tokens && !input->prompt_tokens)) {
        return -1;
    }

    const int64_t prefix_len = int64_t(input->n_image_tokens) + input->n_prompt_tokens;
    if (prefix_len <= 0 || prefix_len > INT32_MAX) {
        return -1;
    }

    try {
        std::vector<int32_t> positions(prefix_len);
        int32_t valid_count = 0;
        for (int64_t i = 0; i < prefix_len; ++i) {
            const float valid = input->prefix_valid[i];
            if (valid != 0.0f && valid != 1.0f) {
                return -1;
            }
            valid_count += int32_t(valid);
            positions[i] = valid_count - 1;
        }
        for (int32_t i = 0; i < input->n_prompt_tokens; ++i) {
            const auto token = input->prompt_tokens[i];
            if (token < 0 || token >= model->prefix->tok_embd->ne[1]) {
                return -1;
            }
        }

        ggml_backend_ptr backend(ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr));
        if (!backend) {
            return -1;
        }
        const auto buft = ggml_backend_get_default_buffer_type(backend.get());
        const size_t depth = model->layers.size();
        ggml_context_ptr cache_ctx(ggml_init({(2 * depth + 1) * ggml_tensor_overhead(), nullptr, true}));
        if (!cache_ctx) {
            return -1;
        }
        llama_model_gemma::pi05_prefix_result cache{};
        ggml_backend_buffer_ptr cache_buffer;
        {
            const size_t nodes = 128 + 96 * depth;
            auto ctx = pi05_graph_context(nodes);
            if (!ctx) {
                return -1;
            }
            auto * images = input->n_image_tokens ? ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32,
                    model->prefix->hparams.n_embd, input->n_image_tokens) : nullptr;
            auto * prompt = input->n_prompt_tokens ?
                    ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I32, input->n_prompt_tokens) : nullptr;
            auto * valid = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, prefix_len);
            auto * pos = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I32, prefix_len);
            for (auto * tensor : {images, prompt, valid, pos}) {
                if (tensor) {
                    ggml_set_input(tensor);
                }
            }

            auto prefix = model->prefix->build_pi05_prefix(ctx.get(), images, prompt, valid, pos, model->embed_type);
            auto * graph = ggml_new_graph_custom(ctx.get(), nodes, false);
            cache.valid = ggml_dup_tensor(cache_ctx.get(), valid);
            for (auto & layer : prefix.kv) {
                layer.k = ggml_cont(ctx.get(), layer.k);
                layer.v = ggml_cont(ctx.get(), layer.v);
                ggml_set_output(layer.k);
                ggml_set_output(layer.v);
                ggml_build_forward_expand(graph, layer.k);
                ggml_build_forward_expand(graph, layer.v);
                cache.kv.push_back({ggml_dup_tensor(cache_ctx.get(), layer.k),
                                    ggml_dup_tensor(cache_ctx.get(), layer.v)});
            }

            ggml_gallocr_ptr alloc(ggml_gallocr_new(buft));
            cache_buffer.reset(ggml_backend_alloc_ctx_tensors(cache_ctx.get(), backend.get()));
            if (!alloc || !cache_buffer || !ggml_gallocr_alloc_graph(alloc.get(), graph)) {
                return -1;
            }
            if (images) {
                ggml_backend_tensor_set(images, input->image_embeddings, 0, ggml_nbytes(images));
            }
            if (prompt) {
                ggml_backend_tensor_set(prompt, input->prompt_tokens, 0, ggml_nbytes(prompt));
            }
            // In a one-layer prefix only positions and embeddings feed its KV.
            ggml_backend_tensor_set(cache.valid, input->prefix_valid, 0, ggml_nbytes(cache.valid));
            if (valid->buffer) {
                ggml_backend_tensor_set(valid, input->prefix_valid, 0, ggml_nbytes(valid));
            }
            ggml_backend_tensor_set(pos, positions.data(), 0, ggml_nbytes(pos));
            if (ggml_backend_graph_compute(backend.get(), graph) != GGML_STATUS_SUCCESS) {
                return -1;
            }
            for (size_t i = 0; i < depth; ++i) {
                ggml_backend_tensor_copy(prefix.kv[i].k, cache.kv[i].k);
                ggml_backend_tensor_copy(prefix.kv[i].v, cache.kv[i].v);
            }
        }

        const size_t nodes = 128 + 128 * depth;
        auto ctx = pi05_graph_context(nodes);
        if (!ctx) {
            return -1;
        }
        auto * x = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, model->action_dim, model->horizon);
        auto * time = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, model->width);
        ggml_set_input(x);
        ggml_set_input(time);
        auto * tokens = pi05_linear_apply(ctx.get(), model->action_in, x);
        auto * cond = ggml_silu(ctx.get(), pi05_linear_apply(ctx.get(), model->time_in, time));
        cond = ggml_silu(ctx.get(), pi05_linear_apply(ctx.get(), model->time_out, cond));
        auto * velocity = model->prefix->build_pi05_action_velocity(ctx.get(), cache, tokens, cond,
                model->layers, model->final_norm, model->action_out.weight, model->action_out.bias, model->embed_type);
        auto * graph = ggml_new_graph_custom(ctx.get(), nodes, false);
        ggml_build_forward_expand(graph, velocity);
        ggml_gallocr_ptr alloc(ggml_gallocr_new(buft));
        if (!alloc || !ggml_gallocr_alloc_graph(alloc.get(), graph)) {
            return -1;
        }

        std::vector<float> current(ggml_nelements(x));
        if (noise) {
            std::copy_n(noise, current.size(), current.begin());
        } else {
            std::mt19937 rng(seed);
            std::normal_distribution<float> normal;
            for (float & value : current) {
                value = normal(rng);
            }
        }
        std::vector<float> update(current.size());
        std::vector<float> time_embedding(model->width);
        const int64_t half = model->width / 2;
        std::vector<float> frequencies(half);
        constexpr float min_period = 0.004f;
        constexpr float max_period = 4.0f;
        constexpr float two_pi = 6.28318530717958647692f;
        for (int64_t i = 0; i < half; ++i) {
            const float fraction = half == 1 ? 0.0f : float(i) / float(half - 1);
            const float period = min_period * std::pow(max_period / min_period, fraction);
            frequencies[i] = (1.0f / period) * two_pi;
        }

        const float dt = -1.0f / float(num_steps);
        for (float t = 1.0f; t >= -dt / 2.0f; t += dt) {
            if (t + dt == t) {
                return -1;
            }
            for (int64_t i = 0; i < half; ++i) {
                const float angle = t * frequencies[i];
                time_embedding[i] = std::sin(angle);
                time_embedding[i + half] = std::cos(angle);
            }
            ggml_backend_tensor_set(x, current.data(), 0, ggml_nbytes(x));
            ggml_backend_tensor_set(time, time_embedding.data(), 0, ggml_nbytes(time));
            if (ggml_backend_graph_compute(backend.get(), graph) != GGML_STATUS_SUCCESS) {
                return -1;
            }
            ggml_backend_tensor_get(velocity, update.data(), 0, ggml_nbytes(velocity));
            for (size_t i = 0; i < current.size(); ++i) {
                current[i] += dt * update[i];
            }
        }
        std::copy(current.begin(), current.end(), actions);
        return 0;
    } catch (const std::exception & e) {
        LLAMA_LOG_ERROR("%s: %s\n", __func__, e.what());
        return -1;
    }
}


