"""
Core quantization math: per-group asymmetric quantization.

For a weight tensor W and group_size g:
  - Split W into groups of g contiguous elements along the last dimension
  - For each group: scale = (max - min) / (2^bits - 1)
                    zero_point = round(-min / scale)
                    quant  = clamp(round(W / scale + zp), 0, 2^bits - 1)
                    dequant = (quant - zp) * scale
"""

import torch
import torch.nn as nn
from torch import Tensor

try:
    from transformers.pytorch_utils import Conv1D as _HF_Conv1D
except ImportError:
    _HF_Conv1D = None

# Tuple of module types that act as linear projections
_LINEAR_TYPES = (nn.Linear,) if _HF_Conv1D is None else (nn.Linear, _HF_Conv1D)


def is_linear_like(module: nn.Module) -> bool:
    """True for nn.Linear and HuggingFace Conv1D (used in GPT-2 etc.)."""
    return isinstance(module, _LINEAR_TYPES)


def get_weight_2d(module: nn.Module) -> torch.Tensor:
    """
    Return the weight in [out_features, in_features] orientation.
    Conv1D stores weight as [in_features, out_features], so we transpose it.
    """
    if _HF_Conv1D is not None and isinstance(module, _HF_Conv1D):
        return module.weight.data.T  # [in, out] → [out, in]
    return module.weight.data         # nn.Linear is already [out, in]


def set_weight_2d(module: nn.Module, W_q: torch.Tensor) -> None:
    """
    Write a quantized weight (in [out, in] orientation) back into the module,
    transposing for Conv1D.
    """
    if _HF_Conv1D is not None and isinstance(module, _HF_Conv1D):
        module.weight.data = W_q.T.to(module.weight.dtype)  # [out, in] → [in, out]
    else:
        module.weight.data = W_q.to(module.weight.dtype)


def quantize_weight(
    weight: Tensor,
    bits: int,
    group_size: int = 128,
) -> Tensor:
    """
    Quantize a weight tensor using per-group asymmetric quantization and
    immediately dequantize back to float32 (simulated quantization).

    Args:
        weight:     Weight tensor, shape [out_features, in_features].
        bits:       Number of quantization bits (e.g. 2, 4, 8).
        group_size: Number of elements per quantization group (along in_features).
                    Use -1 to quantize the entire row as one group.

    Returns:
        Dequantized weight tensor of the same shape and dtype as the input.
    """
    orig_shape = weight.shape
    orig_dtype = weight.dtype
    W = weight.float()  # work in float32 for precision

    # Reshape to [..., num_groups, group_size]
    if group_size == -1 or group_size >= W.shape[-1]:
        # Whole-row quantization
        W_grouped = W.reshape(-1, 1, W.shape[-1])
    else:
        in_features = W.shape[-1]
        assert in_features % group_size == 0, (
            f"in_features={in_features} must be divisible by group_size={group_size}"
        )
        num_groups = in_features // group_size
        W_grouped = W.reshape(-1, num_groups, group_size)  # [rows, G, g]

    n_levels = 2**bits - 1

    # Per-group min/max
    w_min = W_grouped.amin(dim=-1, keepdim=True)
    w_max = W_grouped.amax(dim=-1, keepdim=True)

    scale = (w_max - w_min).clamp(min=1e-8) / n_levels
    zero_point = (-w_min / scale).round().clamp(0, n_levels)

    # Quantize
    W_q = (W_grouped / scale + zero_point).round().clamp(0, n_levels)
    # Dequantize
    W_dq = (W_q - zero_point) * scale

    return W_dq.reshape(orig_shape).to(orig_dtype)


def compute_model_size_mb(
    model: torch.nn.Module,
    linear_bits: int,
    group_size: int = 128,
) -> float:
    """
    Estimate compressed model size in MB.

    Linear layer weights are stored at `linear_bits` precision.
    Every group_size elements need one fp16 scale + one fp16 zero_point (2 bytes each).
    All non-linear parameters (embeddings, norms, biases) stay at fp16 (2 bytes).
    """
    linear_params = 0
    nonlinear_params = 0

    for name, param in model.named_parameters():
        # Identify weight matrices from nn.Linear (not biases, not embeddings)
        if param.dim() >= 2 and "weight" in name and _is_linear_weight(model, name):
            linear_params += param.numel()
        else:
            nonlinear_params += param.numel()

    # Weight storage (packed integers, conceptually)
    weight_bytes = linear_params * linear_bits / 8

    # Scale + zero_point overhead: fp16 each, per group
    effective_group = group_size if group_size > 0 else linear_params
    scale_bytes = (linear_params / effective_group) * 2 * 2  # 2 tensors × 2 bytes

    # Non-linear params stay fp16
    other_bytes = nonlinear_params * 2

    return (weight_bytes + scale_bytes + other_bytes) / 1e6


def _is_linear_weight(model: torch.nn.Module, param_name: str) -> bool:
    """Check if a named parameter belongs to a linear-like layer (nn.Linear or Conv1D)."""
    parts = param_name.split(".")
    current = model
    for part in parts[:-1]:
        current = getattr(current, part, None)
        if current is None:
            return False
    return is_linear_like(current)
