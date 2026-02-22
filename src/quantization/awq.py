"""
Activation-aware Weight Quantization (AWQ).

Key insight from the AWQ paper (Lin et al., 2023):
  Not all weights are equally important. Weights that interact with
  input channels that have large activation magnitudes contribute
  disproportionately to the layer output.  If we scale those channels up
  before quantization (and scale them back down afterwards), we protect
  the important weights from rounding error without changing the overall
  computation.

Algorithm per linear layer:
  1. Collect per-channel input activation magnitude: x_max[c] = mean |x[:, c]|
     over calibration samples.
  2. Grid-search α ∈ {0.1, 0.3, 0.5, 0.7, 0.9}:
       scales  = x_max ^ α / mean(x_max ^ α)          # [in_features]
       W_sc    = W * scales                             # scale columns
       W_q_sc  = dequant(quant(W_sc))                  # quantize scaled weights
       W_q     = W_q_sc / scales                        # un-scale
       error   = ||W_q - W||_F
  3. Replace W with W_q for the best α.

The search over α finds the smoothing strength that best equalises the
quantization error across channels.
"""

import copy
import torch
import torch.nn as nn
from tqdm import tqdm

from .base import quantize_weight, compute_model_size_mb, is_linear_like, get_weight_2d, set_weight_2d


# ─────────────────────────────────────────────────────────────────────────────
# Calibration hook
# ─────────────────────────────────────────────────────────────────────────────

class _ActHook:
    """Accumulates the mean absolute activation per input channel."""

    def __init__(self) -> None:
        self.x_sum: torch.Tensor | None = None
        self.n_samples: int = 0

    def __call__(self, module: nn.Module, inp: tuple, out: torch.Tensor) -> None:
        x = inp[0].detach().float()          # [batch, seq, in_features] or [batch, in_features]
        x_flat = x.reshape(-1, x.shape[-1])  # [tokens, in_features]
        batch_mean = x_flat.abs().mean(dim=0)  # [in_features]

        if self.x_sum is None:
            self.x_sum = batch_mean
        else:
            self.x_sum = self.x_sum + batch_mean
        self.n_samples += 1

    @property
    def x_max(self) -> torch.Tensor:
        if self.x_sum is None or self.n_samples == 0:
            raise RuntimeError("No activations collected.")
        return self.x_sum / self.n_samples


# ─────────────────────────────────────────────────────────────────────────────
# Per-layer AWQ scaling
# ─────────────────────────────────────────────────────────────────────────────

_ALPHA_GRID = [0.1, 0.3, 0.5, 0.7, 0.9]


def _find_best_awq_scales(
    weight: torch.Tensor,
    x_max: torch.Tensor,
    bits: int,
    group_size: int,
) -> torch.Tensor:
    """
    Grid-search for the best per-channel scaling vector.

    Args:
        weight:  [out_features, in_features] float32
        x_max:   [in_features] — mean absolute activation per channel
        bits:    quantization bit-width
        group_size: per-group quantization group size

    Returns:
        best_scales: [in_features] float32 scaling vector
    """
    W = weight.float()
    x = x_max.float().clamp(min=1e-8)

    best_err = float("inf")
    best_scales = torch.ones(W.shape[1], device=W.device)

    for alpha in _ALPHA_GRID:
        scales = x.pow(alpha)
        scales = scales / scales.mean()         # normalise so ||scales||_1 is stable
        scales = scales.clamp(min=1e-4)

        # Scale columns of W, quantize, un-scale
        W_sc = W * scales.unsqueeze(0)          # [out, in]
        W_q_sc = quantize_weight(W_sc, bits=bits, group_size=group_size)
        W_q = W_q_sc / scales.unsqueeze(0)

        err = (W_q - W).pow(2).mean().item()
        if err < best_err:
            best_err = err
            best_scales = scales.clone()

    return best_scales


# ─────────────────────────────────────────────────────────────────────────────
# Public API
# ─────────────────────────────────────────────────────────────────────────────

def apply_awq(
    model: nn.Module,
    calibration_inputs: list[torch.Tensor],
    bits: int,
    group_size: int = 128,
    verbose: bool = True,
) -> tuple[nn.Module, float]:
    """
    Clone the model and apply AWQ to all nn.Linear weight matrices.

    Args:
        model:               FP16/FP32 base model (not modified in place).
        calibration_inputs:  List of input_ids tensors [batch, seq_len] on the
                             correct device, used to gather activation stats.
        bits:                Quantization bit-width (2, 4, or 8).
        group_size:          Per-group quantization group size.
        verbose:             Show progress bars.

    Returns:
        (quantized_model, size_mb)
    """
    # ── Step 1: collect activation stats on the original model ──────────────
    hooks: dict[str, _ActHook] = {}
    handles = []

    for name, module in model.named_modules():
        if is_linear_like(module):
            hook = _ActHook()
            hooks[name] = hook
            handles.append(module.register_forward_hook(hook))

    model.eval()
    with torch.no_grad():
        calib_iter = tqdm(calibration_inputs, desc="AWQ calibration", leave=False) if verbose else calibration_inputs
        for input_ids in calib_iter:
            model(input_ids)

    for h in handles:
        h.remove()

    # ── Step 2: apply AWQ scaling + quantization on a deep copy ─────────────
    q_model = copy.deepcopy(model)
    q_model.eval()

    linear_modules = [
        (name, module)
        for name, module in q_model.named_modules()
        if is_linear_like(module)
    ]

    iterator = (
        tqdm(linear_modules, desc=f"AWQ INT{bits} — applying scales", leave=False)
        if verbose else linear_modules
    )

    with torch.no_grad():
        for name, module in iterator:
            if name not in hooks:
                continue

            hook = hooks[name]
            try:
                x_max = hook.x_max.to(module.weight.device)
            except RuntimeError:
                # No activations captured (e.g. a layer never called during calib)
                x_max = torch.ones(module.weight.shape[1], device=module.weight.device)

            W = get_weight_2d(module).float()  # always [out, in]

            # Guard: x_max dimension must match in_features
            if x_max.shape[0] != W.shape[1]:
                x_max = torch.ones(W.shape[1], device=W.device)

            best_scales = _find_best_awq_scales(W, x_max, bits=bits, group_size=group_size)

            # Apply best scaling and quantize (scale is per input-channel = per column)
            W_sc = W * best_scales.unsqueeze(0)
            W_q_sc = quantize_weight(W_sc, bits=bits, group_size=group_size)
            W_q = W_q_sc / best_scales.unsqueeze(0)

            set_weight_2d(module, W_q)  # writes back, transposing Conv1D if needed

    size_mb = compute_model_size_mb(q_model, linear_bits=bits, group_size=group_size)
    return q_model, size_mb
