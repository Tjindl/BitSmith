/*
 * BitSmith — scalar (portable) implementations of all ops.
 *
 * These are used on non-ARM platforms and as a reference for verifying
 * the NEON kernel output.  Every function here is O(n) or O(out×in)
 * with no platform-specific intrinsics.
 */

#include "ops.hpp"

#include <cmath>
#include <cstring>
#include <algorithm>
#include <limits>

// ─────────────────────────────────────────────────────────────────────────────
// Helpers
// ─────────────────────────────────────────────────────────────────────────────

// ─────────────────────────────────────────────────────────────────────────────
// INT4 matrix-vector multiply (scalar reference)
// On ARM64 (BITSMITH_NEON) the NEON version in ops_neon.cpp is used instead.
// ─────────────────────────────────────────────────────────────────────────────

#ifndef BITSMITH_NEON

// Extract the k-th INT4 value from a packed buffer.
// packed_byte[k/2]:  lo nibble = w[even], hi nibble = w[odd]
static inline float dequant_int4(
    const uint8_t* W_packed,
    int k,
    float scale,
    float zero)
{
    uint8_t byte = W_packed[k / 2];
    uint8_t nibble = (k & 1) ? (byte >> 4) : (byte & 0x0F);
    return (static_cast<float>(nibble) - zero) * scale;
}
void int4_matvec(
    const uint8_t* __restrict__ W_packed,
    const float*   __restrict__ x,
    const float*   __restrict__ scales,
    const float*   __restrict__ zeros,
    const float*   __restrict__ bias,
    float*         __restrict__ y,
    int out_features,
    int in_features,
    int group_size)
{
    const int n_groups = in_features / group_size;

    for (int o = 0; o < out_features; o++) {
        double acc = 0.0;
        const uint8_t* Wo = W_packed + o * (in_features / 2);
        const float*   so = scales   + o * n_groups;
        const float*   zo = zeros    + o * n_groups;

        for (int g = 0; g < n_groups; g++) {
            float s = so[g];
            float z = zo[g];
            int base = g * group_size;
            for (int i = 0; i < group_size; i++) {
                float w = dequant_int4(Wo, base + i, s, z);
                acc += static_cast<double>(w) * static_cast<double>(x[base + i]);
            }
        }

        y[o] = static_cast<float>(acc) + (bias ? bias[o] : 0.f);
    }
}
#endif // !BITSMITH_NEON (int4_matvec)

// ─────────────────────────────────────────────────────────────────────────────
// The functions below are only compiled on non-NEON platforms.
// On ARM64 (BITSMITH_NEON), ops_neon.cpp provides NEON-accelerated versions.
// ─────────────────────────────────────────────────────────────────────────────

#ifndef BITSMITH_NEON

// ─────────────────────────────────────────────────────────────────────────────
// FP32 matrix-vector multiply
// ─────────────────────────────────────────────────────────────────────────────

void f32_matvec(
    const float* __restrict__ W,
    const float* __restrict__ x,
    const float* __restrict__ bias,
    float*       __restrict__ y,
    int out_features,
    int in_features)
{
    for (int o = 0; o < out_features; o++) {
        double acc = 0.0;
        const float* row = W + o * in_features;
        for (int i = 0; i < in_features; i++) {
            acc += static_cast<double>(row[i]) * static_cast<double>(x[i]);
        }
        y[o] = static_cast<float>(acc) + (bias ? bias[o] : 0.f);
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// Layer normalisation
// ─────────────────────────────────────────────────────────────────────────────

void layernorm(
    const float* __restrict__ x,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    float*       __restrict__ y,
    int n,
    float eps)
{
    // Compute mean
    double sum = 0.0;
    for (int i = 0; i < n; i++) sum += x[i];
    float mean = static_cast<float>(sum / n);

    // Compute variance
    double var_sum = 0.0;
    for (int i = 0; i < n; i++) {
        double d = x[i] - mean;
        var_sum += d * d;
    }
    float inv_std = 1.f / std::sqrt(static_cast<float>(var_sum / n) + eps);

    // Normalise, scale, shift
    for (int i = 0; i < n; i++) {
        y[i] = (x[i] - mean) * inv_std * weight[i] + bias[i];
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// GELU (tanh approximation, in-place)
// ─────────────────────────────────────────────────────────────────────────────

static constexpr float SQRT_2_OVER_PI = 0.7978845608028654f;  // sqrt(2/π)
static constexpr float GELU_COEF      = 0.044715f;

void gelu_inplace(float* x, int n)
{
    for (int i = 0; i < n; i++) {
        float v = x[i];
        float inner = SQRT_2_OVER_PI * (v + GELU_COEF * v * v * v);
        x[i] = 0.5f * v * (1.f + std::tanh(inner));
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// Softmax (in-place, numerically stable)
// ─────────────────────────────────────────────────────────────────────────────

void softmax_inplace(float* x, int n)
{
    float max_val = *std::max_element(x, x + n);
    float sum = 0.f;
    for (int i = 0; i < n; i++) {
        x[i] = std::exp(x[i] - max_val);
        sum += x[i];
    }
    float inv_sum = 1.f / sum;
    for (int i = 0; i < n; i++) x[i] *= inv_sum;
}

// ─────────────────────────────────────────────────────────────────────────────
// Element-wise add
// ─────────────────────────────────────────────────────────────────────────────

void vec_add(const float* a, const float* b, float* c, int n)
{
    for (int i = 0; i < n; i++) c[i] = a[i] + b[i];
}

#endif // !BITSMITH_NEON
