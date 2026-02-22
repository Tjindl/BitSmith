#include "gpt2.hpp"
#include "ops.hpp"

#include <cstring>
#include <cmath>
#include <stdexcept>
#include <algorithm>
#include <limits>

// ─────────────────────────────────────────────────────────────────────────────
// QuantLinear::forward
// ─────────────────────────────────────────────────────────────────────────────

void QuantLinear::forward(const float* x, float* y) const
{
    int4_matvec(
        weight.data(),
        x,
        scales.data(),
        zeros.data(),
        bias.empty() ? nullptr : bias.data(),
        y,
        out_features,
        in_features,
        group_size);
}

// ─────────────────────────────────────────────────────────────────────────────
// F32Linear::forward
// ─────────────────────────────────────────────────────────────────────────────

void F32Linear::forward(const float* x, float* y) const
{
    f32_matvec(
        weight.data(),
        x,
        bias.empty() ? nullptr : bias.data(),
        y,
        out_features,
        in_features);
}

// ─────────────────────────────────────────────────────────────────────────────
// LayerNorm::forward
// ─────────────────────────────────────────────────────────────────────────────

void LayerNorm::forward(const float* x, float* y) const
{
    layernorm(x, weight.data(), bias.data(), y, n, eps);
}

// ─────────────────────────────────────────────────────────────────────────────
// Helper: get a required tensor from WeightsFile
// ─────────────────────────────────────────────────────────────────────────────

static const RawTensor& get_tensor(const WeightsFile& wf, const std::string& name)
{
    auto it = wf.tensors.find(name);
    if (it == wf.tensors.end()) {
        throw std::runtime_error("gpt2: missing tensor: " + name);
    }
    return it->second;
}

static std::vector<float> get_f32(const WeightsFile& wf, const std::string& name)
{
    const RawTensor& t = get_tensor(wf, name);
    if (t.dtype != DTYPE_F32) {
        throw std::runtime_error("gpt2: tensor " + name + " is not float32");
    }
    const float* ptr = t.f32();
    return std::vector<float>(ptr, ptr + t.numel());
}

static void load_quant_linear(
    QuantLinear&      layer,
    const WeightsFile& wf,
    const std::string& prefix,
    int out_features,
    int in_features,
    int group_size,
    bool has_bias = true)
{
    layer.out_features = out_features;
    layer.in_features  = in_features;
    layer.group_size   = group_size;

    // Packed INT4 weights
    const RawTensor& wt = get_tensor(wf, prefix + ".weight");
    layer.weight.assign(wt.u8(), wt.u8() + wt.data.size());

    // Scales and zeros (float32)
    layer.scales = get_f32(wf, prefix + ".scales");
    layer.zeros  = get_f32(wf, prefix + ".zeros");

    // Bias (float32, optional)
    if (has_bias) {
        auto it = wf.tensors.find(prefix + ".bias");
        if (it != wf.tensors.end()) {
            const float* p = it->second.f32();
            layer.bias.assign(p, p + it->second.numel());
        }
    }
}

static void load_layer_norm(
    LayerNorm&         ln,
    const WeightsFile& wf,
    const std::string& prefix,
    int n)
{
    ln.n      = n;
    ln.weight = get_f32(wf, prefix + ".weight");
    ln.bias   = get_f32(wf, prefix + ".bias");
}

// ─────────────────────────────────────────────────────────────────────────────
// GPT2Model::load
// ─────────────────────────────────────────────────────────────────────────────

void GPT2Model::load(const WeightsFile& wf)
{
    const WeightsHeader& h = wf.header;
    config.n_layers   = static_cast<int>(h.n_layers);
    config.n_heads    = static_cast<int>(h.n_heads);
    config.d_model    = static_cast<int>(h.d_model);
    config.d_ff       = config.d_model * 4;
    config.vocab_size = static_cast<int>(h.vocab_size);
    config.max_seq_len= static_cast<int>(h.max_seq_len);
    config.bits       = static_cast<int>(h.bits);
    config.group_size = static_cast<int>(h.group_size);

    const int D  = config.d_model;
    const int FF = config.d_ff;
    const int V  = config.vocab_size;
    const int GS = config.group_size;

    // Embeddings (float32)
    wte = get_f32(wf, "wte");
    wpe = get_f32(wf, "wpe");

    // Transformer blocks
    blocks.resize(config.n_layers);
    for (int i = 0; i < config.n_layers; i++) {
        std::string p = "h." + std::to_string(i);
        TransformerBlock& b = blocks[i];

        load_layer_norm(b.ln_1, wf, p + ".ln_1", D);
        load_layer_norm(b.ln_2, wf, p + ".ln_2", D);

        // c_attn: input D → output 3D (Q+K+V concatenated)
        load_quant_linear(b.c_attn, wf, p + ".attn.c_attn", 3 * D, D, GS, /*has_bias=*/true);

        // c_proj: input D → output D
        load_quant_linear(b.c_proj, wf, p + ".attn.c_proj", D, D, GS, /*has_bias=*/true);

        // MLP
        load_quant_linear(b.mlp_fc,   wf, p + ".mlp.c_fc",   FF, D,  GS, true);
        load_quant_linear(b.mlp_proj, wf, p + ".mlp.c_proj",  D,  FF, GS, true);
    }

    load_layer_norm(ln_f, wf, "ln_f", D);
}

// ─────────────────────────────────────────────────────────────────────────────
// Scaled dot-product attention (single head, causal)
//
// Q : [seq_len, head_dim]
// K : [seq_len, head_dim]
// V : [seq_len, head_dim]
// out: [seq_len, head_dim]
// ─────────────────────────────────────────────────────────────────────────────

static void attention_head(
    const float* Q,
    const float* K,
    const float* V,
    float*       out,
    int seq_len,
    int head_dim)
{
    const float scale = 1.f / std::sqrt(static_cast<float>(head_dim));
    // Scores [seq_len, seq_len] — causal mask applied below
    std::vector<float> scores(seq_len * seq_len, -1e9f);

    // Compute Q @ K^T * scale (lower-triangular only for causal mask)
    for (int i = 0; i < seq_len; i++) {
        const float* qi = Q + i * head_dim;
        for (int j = 0; j <= i; j++) {
            const float* kj = K + j * head_dim;
            float dot = 0.f;
            for (int d = 0; d < head_dim; d++) dot += qi[d] * kj[d];
            scores[i * seq_len + j] = dot * scale;
        }
        // Softmax row i in-place
        softmax_inplace(scores.data() + i * seq_len, seq_len);
    }

    // Compute attn @ V → out
    std::fill(out, out + seq_len * head_dim, 0.f);
    for (int i = 0; i < seq_len; i++) {
        float* oi = out + i * head_dim;
        for (int j = 0; j < seq_len; j++) {
            float a = scores[i * seq_len + j];
            if (a < 1e-10f) continue;  // skip near-zero (masked) entries
            const float* vj = V + j * head_dim;
            for (int d = 0; d < head_dim; d++) oi[d] += a * vj[d];
        }
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// GPT2Model::forward
// ─────────────────────────────────────────────────────────────────────────────

std::vector<float> GPT2Model::forward(const std::vector<int>& token_ids) const
{
    const int S  = static_cast<int>(token_ids.size());
    const int D  = config.d_model;
    const int H  = config.n_heads;
    const int HD = config.head_dim();
    const int FF = config.d_ff;
    const int V  = config.vocab_size;

    if (S == 0) return std::vector<float>(V, 0.f);
    if (S > config.max_seq_len) {
        throw std::runtime_error("gpt2: sequence length " + std::to_string(S) +
                                 " exceeds max_seq_len " + std::to_string(config.max_seq_len));
    }

    // ── Embedding lookup: x[s, d] = wte[token_ids[s], d] + wpe[s, d] ──────
    std::vector<float> x(S * D);
    for (int s = 0; s < S; s++) {
        int tid = token_ids[s];
        if (tid < 0 || tid >= V) {
            throw std::runtime_error("gpt2: invalid token id " + std::to_string(tid));
        }
        const float* emb = wte.data() + tid * D;
        const float* pos = wpe.data() + s   * D;
        float*       xs  = x.data()   + s   * D;
        vec_add(emb, pos, xs, D);
    }

    // Reusable temporary buffers
    std::vector<float> h(S * D);          // layer-normed input
    std::vector<float> qkv(S * 3 * D);   // QKV concatenated
    std::vector<float> attn_out(S * D);   // multi-head attention output
    std::vector<float> proj_out(S * D);   // c_proj / mlp_proj output
    std::vector<float> ff_h(S * FF);      // MLP hidden
    std::vector<float> tmp(S * D);        // scratch

    // ── Transformer blocks ───────────────────────────────────────────────────
    for (int layer = 0; layer < config.n_layers; layer++) {
        const TransformerBlock& blk = blocks[layer];

        // ── 1. Pre-attention LayerNorm ────────────────────────────────────
        for (int s = 0; s < S; s++) {
            blk.ln_1.forward(x.data() + s * D, h.data() + s * D);
        }

        // ── 2. QKV projection: h [S,D] → qkv [S, 3*D] ───────────────────
        for (int s = 0; s < S; s++) {
            blk.c_attn.forward(h.data() + s * D, qkv.data() + s * 3 * D);
        }

        // ── 3. Multi-head attention ───────────────────────────────────────
        // Reshape qkv into Q, K, V each [S, H, HD]
        // qkv layout per token: [Q[0..D-1], K[D..2D-1], V[2D..3D-1]]
        // We process each head independently.
        std::vector<float> Q_head(S * HD);
        std::vector<float> K_head(S * HD);
        std::vector<float> V_head(S * HD);
        std::vector<float> A_head(S * HD);

        std::fill(attn_out.begin(), attn_out.end(), 0.f);

        for (int h_idx = 0; h_idx < H; h_idx++) {
            // Extract this head's Q, K, V from qkv
            for (int s = 0; s < S; s++) {
                const float* qkv_s = qkv.data() + s * 3 * D;
                // Q: first  D floats, head h_idx starts at h_idx*HD
                std::memcpy(Q_head.data() + s * HD, qkv_s +          h_idx * HD, HD * sizeof(float));
                // K: second D floats
                std::memcpy(K_head.data() + s * HD, qkv_s + D      + h_idx * HD, HD * sizeof(float));
                // V: third  D floats
                std::memcpy(V_head.data() + s * HD, qkv_s + 2 * D  + h_idx * HD, HD * sizeof(float));
            }

            attention_head(
                Q_head.data(), K_head.data(), V_head.data(),
                A_head.data(), S, HD);

            // Scatter A_head [S, HD] back into attn_out [S, D] at offset h_idx*HD
            for (int s = 0; s < S; s++) {
                float* out_s = attn_out.data() + s * D + h_idx * HD;
                std::memcpy(out_s, A_head.data() + s * HD, HD * sizeof(float));
            }
        }

        // ── 4. Output projection + residual: x += c_proj(attn_out) ────────
        for (int s = 0; s < S; s++) {
            blk.c_proj.forward(attn_out.data() + s * D, proj_out.data() + s * D);
        }
        for (int s = 0; s < S; s++) {
            vec_add(x.data() + s * D, proj_out.data() + s * D, x.data() + s * D, D);
        }

        // ── 5. Pre-MLP LayerNorm ──────────────────────────────────────────
        for (int s = 0; s < S; s++) {
            blk.ln_2.forward(x.data() + s * D, h.data() + s * D);
        }

        // ── 6. MLP: h → FF → GELU → D + residual ─────────────────────────
        for (int s = 0; s < S; s++) {
            blk.mlp_fc.forward(h.data() + s * D, ff_h.data() + s * FF);
        }
        gelu_inplace(ff_h.data(), S * FF);
        for (int s = 0; s < S; s++) {
            blk.mlp_proj.forward(ff_h.data() + s * FF, proj_out.data() + s * D);
        }
        for (int s = 0; s < S; s++) {
            vec_add(x.data() + s * D, proj_out.data() + s * D, x.data() + s * D, D);
        }
    }

    // ── Final LayerNorm on the last token position ────────────────────────
    std::vector<float> last_hidden(D);
    ln_f.forward(x.data() + (S - 1) * D, last_hidden.data());

    // ── LM head: weight-tied to wte (transpose multiply) ─────────────────
    // logits[v] = dot(last_hidden, wte[v])
    std::vector<float> logits(V);
    f32_matvec(wte.data(), last_hidden.data(), nullptr, logits.data(), V, D);

    return logits;
}
