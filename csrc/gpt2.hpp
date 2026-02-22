#pragma once
/*
 * BitSmith — GPT-2 model structs and forward-pass declaration.
 *
 * Weight matrices for linear layers are stored in INT4-packed format
 * (two 4-bit values per byte), with separate float32 scales and zeros.
 *
 * GPT-2 Small config:
 *   d_model=768, n_heads=12, head_dim=64, d_ff=3072, n_layers=12, vocab=50257
 */

#include <cstdint>
#include <string>
#include <vector>
#include "weights_io.hpp"

// ─────────────────────────────────────────────────────────────────────────────
// Model hyper-parameters
// ─────────────────────────────────────────────────────────────────────────────

struct GPT2Config {
    int n_layers;
    int n_heads;
    int d_model;
    int d_ff;        // = 4 * d_model
    int vocab_size;
    int max_seq_len;
    int bits;
    int group_size;

    int head_dim() const { return d_model / n_heads; }
};

// ─────────────────────────────────────────────────────────────────────────────
// INT4-quantised linear layer
// ─────────────────────────────────────────────────────────────────────────────

struct QuantLinear {
    std::vector<uint8_t> weight;  // packed nibbles [out, in/2]
    std::vector<float>   scales;  // [out * (in/group_size)]  row-major
    std::vector<float>   zeros;   // [out * (in/group_size)]
    std::vector<float>   bias;    // [out] — may be empty
    int out_features;
    int in_features;
    int group_size;

    // Execute: y = int4_matvec(x) + bias
    void forward(const float* x, float* y) const;
};

// ─────────────────────────────────────────────────────────────────────────────
// Float32 linear layer (used for lm_head / embedding projection)
// ─────────────────────────────────────────────────────────────────────────────

struct F32Linear {
    std::vector<float> weight;  // [out, in]
    std::vector<float> bias;    // [out] — may be empty
    int out_features;
    int in_features;

    void forward(const float* x, float* y) const;
};

// ─────────────────────────────────────────────────────────────────────────────
// Layer normalisation
// ─────────────────────────────────────────────────────────────────────────────

struct LayerNorm {
    std::vector<float> weight;  // [d_model]
    std::vector<float> bias;    // [d_model]
    int n;
    float eps = 1e-5f;

    void forward(const float* x, float* y) const;
};

// ─────────────────────────────────────────────────────────────────────────────
// One GPT-2 transformer block
// ─────────────────────────────────────────────────────────────────────────────

struct TransformerBlock {
    LayerNorm  ln_1, ln_2;
    QuantLinear c_attn;    // [3*d_model, d_model] — produces Q, K, V concat
    QuantLinear c_proj;    // [d_model, d_model]   — output projection
    QuantLinear mlp_fc;    // [4*d_model, d_model]
    QuantLinear mlp_proj;  // [d_model, 4*d_model]
};

// ─────────────────────────────────────────────────────────────────────────────
// Full GPT-2 model
// ─────────────────────────────────────────────────────────────────────────────

struct GPT2Model {
    GPT2Config config;

    std::vector<float> wte;  // token embeddings  [vocab_size, d_model]
    std::vector<float> wpe;  // position embeddings [max_seq_len, d_model]

    std::vector<TransformerBlock> blocks;
    LayerNorm ln_f;

    // lm_head shares weights with wte (weight tying in GPT-2)
    // We expose it as an F32Linear that points to wte data.

    // Load from a parsed WeightsFile
    void load(const WeightsFile& wf);

    // Forward pass: token_ids → logits[vocab_size] at the last position
    // Allocates all intermediate buffers internally.
    std::vector<float> forward(const std::vector<int>& token_ids) const;
};
