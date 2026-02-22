/*
 * BitSmith — ARM NEON SIMD implementations.
 *
 * Only compiled when BITSMITH_NEON is defined (ARM64 / Apple Silicon).
 * Falls back transparently to ops_scalar.cpp on x86.
 *
 * ──────────────────────────────────────────────────────────────────────────
 * INT4 Matrix-Vector Multiply — the centrepiece
 * ──────────────────────────────────────────────────────────────────────────
 *
 * Goal: y[o] = Σᵢ dequant(W[o,i]) · x[i] + bias[o]
 *   where dequant(nibble) = (float(nibble) − zero[o,g]) · scale[o,g]
 *   and g = i / group_size
 *
 * INT4 packing: packed_byte[k] = w[2k] | (w[2k+1] << 4)
 *   → lo nibble (bits 3:0) = weight at even input index
 *   → hi nibble (bits 7:4) = weight at odd  input index
 *
 * Per-iteration strategy (16 INT4 values = 8 packed bytes):
 *
 *   1. vld1_u8         Load 8 packed bytes             uint8x8_t
 *   2. vand_u8(0x0F)   Extract lo nibbles → w[even]    uint8x8_t  [w0,w2,w4,w6,w8,w10,w12,w14]
 *      vshr_n_u8(4)    Extract hi nibbles → w[odd]     uint8x8_t  [w1,w3,w5,w7,w9,w11,w13,w15]
 *   3. vmovl_u8  ×2    Widen u8→u16                    uint16x8_t
 *      vmovl_u16 ×4    Widen u16→u32                   uint32x4_t each
 *      vcvtq_f32_u32   Convert to float                float32x4_t ×4
 *   4. vsubq / vmulq   Dequantize: (w_f − vzero)·vscale
 *   5. vuzp1q_f32      Deinterleave x → xe [x0,x2,x4,x6]   (match even nibbles)
 *      vuzp2q_f32                     xo [x1,x3,x5,x7]   (match odd  nibbles)
 *   6. vmlaq_f32       Fused multiply-accumulate
 *   7. vaddvq_f32      Horizontal sum across 4 lanes
 *
 * Four accumulator registers (acc0..acc3) run in parallel to hide
 * FP multiply-accumulate latency on Apple Silicon (M-series ~4 cycles).
 */

#ifdef BITSMITH_NEON

#include "ops.hpp"
#include <arm_neon.h>
#include <cmath>
#include <cstring>
#include <algorithm>

// ─────────────────────────────────────────────────────────────────────────────
// INT4 dot-product for a single output neuron
// ─────────────────────────────────────────────────────────────────────────────

static float int4_dot_neon(
    const uint8_t* __restrict__ Wo,      // [in_features/2] packed row for output o
    const float*   __restrict__ x,       // [in_features]
    const float*   __restrict__ scales_o,// [n_groups] for this output row
    const float*   __restrict__ zeros_o, // [n_groups]
    int in_features,
    int group_size)
{
    const int n_groups = in_features / group_size;

    // Four parallel accumulators to fill FP pipeline slots
    float32x4_t acc0 = vdupq_n_f32(0.f);
    float32x4_t acc1 = vdupq_n_f32(0.f);
    float32x4_t acc2 = vdupq_n_f32(0.f);
    float32x4_t acc3 = vdupq_n_f32(0.f);

    for (int g = 0; g < n_groups; g++) {
        // Broadcast this group's scale and zero across 4 NEON lanes
        float32x4_t vs = vdupq_n_f32(scales_o[g]);
        float32x4_t vz = vdupq_n_f32(zeros_o[g]);

        const uint8_t* wp = Wo + g * (group_size / 2);  // packed bytes for this group
        const float*   xp = x  + g * group_size;         // x values for this group

        // Inner loop: 16 INT4 values (8 bytes) per NEON iteration.
        // group_size must be divisible by 16 (128 % 16 == 0 ✓).
        for (int i = 0; i < group_size; i += 16) {
            // ── Step 1: Load 8 packed bytes = 16 INT4 values ──────────────
            uint8x8_t packed = vld1_u8(wp + (i / 2));

            // ── Step 2: Extract nibbles ────────────────────────────────────
            // lo nibbles → even-indexed weights: w[0], w[2], w[4], …, w[14]
            // hi nibbles → odd-indexed  weights: w[1], w[3], w[5], …, w[15]
            uint8x8_t lo8 = vand_u8(packed, vdup_n_u8(0x0F));
            uint8x8_t hi8 = vshr_n_u8(packed, 4);

            // ── Step 3: Widen u8 → u16 → u32 → float ─────────────────────
            // lo nibbles
            uint16x8_t lo16 = vmovl_u8(lo8);
            float32x4_t wlo0 = vcvtq_f32_u32(vmovl_u16(vget_low_u16(lo16)));   // w[0,2,4,6]
            float32x4_t wlo1 = vcvtq_f32_u32(vmovl_u16(vget_high_u16(lo16)));  // w[8,10,12,14]

            // hi nibbles
            uint16x8_t hi16 = vmovl_u8(hi8);
            float32x4_t whi0 = vcvtq_f32_u32(vmovl_u16(vget_low_u16(hi16)));   // w[1,3,5,7]
            float32x4_t whi1 = vcvtq_f32_u32(vmovl_u16(vget_high_u16(hi16)));  // w[9,11,13,15]

            // ── Step 4: Dequantize: (w_float − zero) × scale ─────────────
            wlo0 = vmulq_f32(vsubq_f32(wlo0, vz), vs);
            wlo1 = vmulq_f32(vsubq_f32(wlo1, vz), vs);
            whi0 = vmulq_f32(vsubq_f32(whi0, vz), vs);
            whi1 = vmulq_f32(vsubq_f32(whi1, vz), vs);

            // ── Step 5: Load x and deinterleave into even/odd ─────────────
            // x[i..i+7]: we need even-indexed to pair with lo nibbles,
            // odd-indexed to pair with hi nibbles.
            //
            // vuzp1q_f32(a,b) = [a[0], a[2], b[0], b[2]]  (even elements)
            // vuzp2q_f32(a,b) = [a[1], a[3], b[1], b[3]]  (odd  elements)
            float32x4_t x0 = vld1q_f32(xp + i);       // x[i+0..3]
            float32x4_t x1 = vld1q_f32(xp + i + 4);   // x[i+4..7]
            float32x4_t x2 = vld1q_f32(xp + i + 8);   // x[i+8..11]
            float32x4_t x3 = vld1q_f32(xp + i + 12);  // x[i+12..15]

            float32x4_t xe0 = vuzp1q_f32(x0, x1);  // x[i+0, i+2, i+4, i+6]  ← even
            float32x4_t xe1 = vuzp1q_f32(x2, x3);  // x[i+8, i+10,i+12,i+14]
            float32x4_t xo0 = vuzp2q_f32(x0, x1);  // x[i+1, i+3, i+5, i+7]  ← odd
            float32x4_t xo1 = vuzp2q_f32(x2, x3);  // x[i+9, i+11,i+13,i+15]

            // ── Step 6: Fused multiply-accumulate ─────────────────────────
            // lo (even) weights × even x
            acc0 = vmlaq_f32(acc0, wlo0, xe0);
            acc1 = vmlaq_f32(acc1, wlo1, xe1);
            // hi (odd) weights × odd x
            acc2 = vmlaq_f32(acc2, whi0, xo0);
            acc3 = vmlaq_f32(acc3, whi1, xo1);
        }
    }

    // ── Step 7: Reduce four accumulator vectors to a scalar ───────────────
    // Pairwise add, then horizontal sum
    float32x4_t sum01 = vaddq_f32(acc0, acc1);
    float32x4_t sum23 = vaddq_f32(acc2, acc3);
    float32x4_t total = vaddq_f32(sum01, sum23);
    return vaddvq_f32(total);  // horizontal sum across 4 lanes
}

// ─────────────────────────────────────────────────────────────────────────────
// Public: INT4 matrix-vector multiply (NEON)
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
    int group_size)
{
    const int n_groups = in_features / group_size;

    for (int o = 0; o < out_features; o++) {
        const uint8_t* Wo = W_packed + o * (in_features / 2);
        const float*   so = scales   + o * n_groups;
        const float*   zo = zeros    + o * n_groups;

        float dot = int4_dot_neon(Wo, x, so, zo, in_features, group_size);
        y[o] = dot + (bias ? bias[o] : 0.f);
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// FP32 matrix-vector multiply (NEON-accelerated)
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
        const float* row = W + o * in_features;
        float32x4_t acc0 = vdupq_n_f32(0.f);
        float32x4_t acc1 = vdupq_n_f32(0.f);
        float32x4_t acc2 = vdupq_n_f32(0.f);
        float32x4_t acc3 = vdupq_n_f32(0.f);

        int i = 0;
        for (; i + 15 < in_features; i += 16) {
            acc0 = vmlaq_f32(acc0, vld1q_f32(row + i),      vld1q_f32(x + i));
            acc1 = vmlaq_f32(acc1, vld1q_f32(row + i + 4),  vld1q_f32(x + i + 4));
            acc2 = vmlaq_f32(acc2, vld1q_f32(row + i + 8),  vld1q_f32(x + i + 8));
            acc3 = vmlaq_f32(acc3, vld1q_f32(row + i + 12), vld1q_f32(x + i + 12));
        }
        float32x4_t total = vaddq_f32(vaddq_f32(acc0, acc1), vaddq_f32(acc2, acc3));
        float result = vaddvq_f32(total);
        for (; i < in_features; i++) result += row[i] * x[i];  // scalar tail

        y[o] = result + (bias ? bias[o] : 0.f);
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// Layer normalisation (scalar — arithmetic is the bottleneck, not memory BW)
// ─────────────────────────────────────────────────────────────────────────────

void layernorm(
    const float* __restrict__ x,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    float*       __restrict__ y,
    int n,
    float eps)
{
    // Mean (NEON pairwise reduction)
    float32x4_t vsum = vdupq_n_f32(0.f);
    int i = 0;
    for (; i + 3 < n; i += 4) vsum = vaddq_f32(vsum, vld1q_f32(x + i));
    float mean = vaddvq_f32(vsum);
    for (; i < n; i++) mean += x[i];
    mean /= static_cast<float>(n);

    // Variance
    float32x4_t vvar = vdupq_n_f32(0.f);
    float32x4_t vmean = vdupq_n_f32(mean);
    i = 0;
    for (; i + 3 < n; i += 4) {
        float32x4_t d = vsubq_f32(vld1q_f32(x + i), vmean);
        vvar = vmlaq_f32(vvar, d, d);
    }
    float var = vaddvq_f32(vvar);
    for (; i < n; i++) { float d = x[i] - mean; var += d * d; }
    float inv_std = 1.f / std::sqrt(var / static_cast<float>(n) + eps);

    // Normalise + affine
    float32x4_t vis = vdupq_n_f32(inv_std);
    i = 0;
    for (; i + 3 < n; i += 4) {
        float32x4_t normed = vmulq_f32(vsubq_f32(vld1q_f32(x + i), vmean), vis);
        float32x4_t out = vmlaq_f32(vld1q_f32(bias + i), normed, vld1q_f32(weight + i));
        vst1q_f32(y + i, out);
    }
    for (; i < n; i++) y[i] = (x[i] - mean) * inv_std * weight[i] + bias[i];
}

// ─────────────────────────────────────────────────────────────────────────────
// GELU (tanh approximation, in-place) — scalar (tanhf is the bottleneck)
// ─────────────────────────────────────────────────────────────────────────────

static constexpr float SQRT_2_OVER_PI = 0.7978845608028654f;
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
    // Max reduction
    float32x4_t vmax = vdupq_n_f32(-std::numeric_limits<float>::infinity());
    int i = 0;
    for (; i + 3 < n; i += 4) vmax = vmaxq_f32(vmax, vld1q_f32(x + i));
    float max_val = vmaxvq_f32(vmax);
    for (; i < n; i++) max_val = std::max(max_val, x[i]);

    // exp(x - max) and sum
    float sum = 0.f;
    float32x4_t vmx = vdupq_n_f32(max_val);
    i = 0;
    for (; i < n; i++) {
        x[i] = std::exp(x[i] - max_val);
        sum += x[i];
    }
    float inv_sum = 1.f / sum;
    i = 0;
    float32x4_t vis = vdupq_n_f32(inv_sum);
    for (; i + 3 < n; i += 4) vst1q_f32(x + i, vmulq_f32(vld1q_f32(x + i), vis));
    for (; i < n; i++) x[i] *= inv_sum;
}

// ─────────────────────────────────────────────────────────────────────────────
// Element-wise add (NEON)
// ─────────────────────────────────────────────────────────────────────────────

void vec_add(const float* a, const float* b, float* c, int n)
{
    int i = 0;
    for (; i + 3 < n; i += 4)
        vst1q_f32(c + i, vaddq_f32(vld1q_f32(a + i), vld1q_f32(b + i)));
    for (; i < n; i++) c[i] = a[i] + b[i];
}

#endif // BITSMITH_NEON
