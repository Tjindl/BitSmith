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

#include "weights_io.hpp"
#include <cstdint>
#include <string>
#include <vector>

// ─────────────────────────────────────────────────────────────────────────────
// Model hyper-parameters
// ─────────────────────────────────────────────────────────────────────────────

struct GPT2Config {
  int n_layers;
  int n_heads;
  int d_model;
  int d_ff; // = 4 * d_model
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
  const uint8_t *weight = nullptr; // packed nibbles [out, in/2]
  const float *scales = nullptr;   // [out * (in/group_size)]  row-major
  const float *zeros = nullptr;    // [out * (in/group_size)]
  const float *bias = nullptr;     // [out] — may be nullptr
  int out_features;
  int in_features;
  int group_size;

  // Execute: y = int4_matvec(x) + bias
  void forward(const float *x, float *y) const;
};

// ─────────────────────────────────────────────────────────────────────────────
// Float32 linear layer (used for lm_head / embedding projection)
// ─────────────────────────────────────────────────────────────────────────────

struct F32Linear {
  const float *weight = nullptr; // [out, in]
  const float *bias = nullptr;   // [out] — may be nullptr
  int out_features;
  int in_features;

  void forward(const float *x, float *y) const;
};

// ─────────────────────────────────────────────────────────────────────────────
// Layer normalisation
// ─────────────────────────────────────────────────────────────────────────────

struct LayerNorm {
  const float *weight = nullptr; // [d_model]
  const float *bias = nullptr;   // [d_model]
  int n;
  float eps = 1e-5f;

  void forward(const float *x, float *y) const;
};

// ─────────────────────────────────────────────────────────────────────────────
// One GPT-2 transformer block
// ─────────────────────────────────────────────────────────────────────────────

struct TransformerBlock {
  LayerNorm ln_1, ln_2;
  QuantLinear c_attn;   // [3*d_model, d_model] — produces Q, K, V concat
  QuantLinear c_proj;   // [d_model, d_model]   — output projection
  QuantLinear mlp_fc;   // [4*d_model, d_model]
  QuantLinear mlp_proj; // [d_model, 4*d_model]
};

// ─────────────────────────────────────────────────────────────────────────────
// Full GPT-2 model
// ─────────────────────────────────────────────────────────────────────────────

struct GPT2Model {
  GPT2Config config;

  std::shared_ptr<WeightsFile> wf_ptr;
  const float *wte = nullptr; // token embeddings  [vocab_size, d_model]
  const float *wpe = nullptr; // position embeddings [max_seq_len, d_model]

  std::vector<TransformerBlock> blocks;
  LayerNorm ln_f;

  // lm_head shares weights with wte (weight tying in GPT-2)
  // We expose it as an F32Linear that points to wte data.

  // Load from a parsed WeightsFile
  void load(std::shared_ptr<WeightsFile> wf);

  // Forward pass: token_ids → logits[vocab_size] at the last position
  // Allocates all intermediate buffers internally.
  std::vector<float> forward(const std::vector<int> &token_ids) const;
};
