#pragma once
/*
 * BitSmith — core operation declarations.
 *
 * All functions operate on raw float / uint8 arrays (no PyTorch tensors)
 * so they can run without any Python dependency.
 *
 * INT4 packing convention (used throughout):
 *   packed_byte[k] = w[2k] | (w[2k+1] << 4)
 *   lo nibble (bits 3:0) → even-indexed weight
 *   hi nibble (bits 7:4) → odd-indexed weight
 */

#include <cstdint>
#include <cstddef>

// ─────────────────────────────────────────────────────────────────────────────
// INT4 matrix-vector multiply
//
// Computes: y[o] = sum_i( dequant(W[o,i], scale[o,g(i)], zero[o,g(i)]) * x[i] )
//           + bias[o]    where g(i) = i / group_size
//
// W_packed : [out_features, in_features/2]  packed nibbles (lo=even, hi=odd)
// x        : [in_features]                  float32 input
// scales   : [out_features * (in_features/group_size)]  per-group scale  (row-major)
// zeros    : [out_features * (in_features/group_size)]  per-group zero   (float)
// bias     : [out_features] or nullptr
// y        : [out_features]  output (overwritten)
// ─────────────────────────────────────────────────────────────────────────────
void int4_matvec(
    const uint8_t* __restrict__ W_packed,
    const float*   __restrict__ x,
    const float*   __restrict__ scales,
    const float*   __restrict__ zeros,
    const float*   __restrict__ bias,
    float*         __restrict__ y,
    int out_features,
    int in_features,
    int group_size);

// ─────────────────────────────────────────────────────────────────────────────
// FP32 matrix-vector multiply (used for lm_head / embedding projection)
// W : [out, in]   x : [in]   bias : [out] or nullptr   y : [out]
// ─────────────────────────────────────────────────────────────────────────────
void f32_matvec(
    const float* __restrict__ W,
    const float* __restrict__ x,
    const float* __restrict__ bias,
    float*       __restrict__ y,
    int out_features,
    int in_features);

// ─────────────────────────────────────────────────────────────────────────────
// Layer normalisation:  y = (x - mean) / sqrt(var + eps) * weight + bias
// x, y, weight, bias: all [n]
// ─────────────────────────────────────────────────────────────────────────────
void layernorm(
    const float* __restrict__ x,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    float*       __restrict__ y,
    int n,
    float eps = 1e-5f);

// ─────────────────────────────────────────────────────────────────────────────
// GELU activation (tanh approximation, in-place):
//   x[i] = 0.5 * x[i] * (1 + tanh(sqrt(2/π) * (x[i] + 0.044715 * x[i]^3)))
// ─────────────────────────────────────────────────────────────────────────────
void gelu_inplace(float* x, int n);

// ─────────────────────────────────────────────────────────────────────────────
// Softmax (in-place, numerically stable):  x[i] = exp(x[i]-max) / sum
// ─────────────────────────────────────────────────────────────────────────────
void softmax_inplace(float* x, int n);

// ─────────────────────────────────────────────────────────────────────────────
// Element-wise add:  c[i] = a[i] + b[i]
// ─────────────────────────────────────────────────────────────────────────────
void vec_add(const float* a, const float* b, float* c, int n);
