"""
Standard Post-Training Quantization (PTQ) — uniform, per-group, asymmetric.

For each nn.Linear weight matrix in the model, we:
  1. Apply per-group asymmetric quantization at the requested bit-width.
  2. Replace the weight with its dequantized (float) equivalent so that
     the model remains runnable with standard PyTorch ops.

This is "simulated quantization" — the model stores dequantized FP32 weights
but the information content matches `bits` bits per weight.
"""

import copy
import torch
import torch.nn as nn
from tqdm import tqdm

from .base import quantize_weight, compute_model_size_mb, is_linear_like, get_weight_2d, set_weight_2d


def apply_uniform_ptq(
    model: nn.Module,
    bits: int,
    group_size: int = 128,
    verbose: bool = True,
) -> tuple[nn.Module, float]:
    """
    Clone the model and apply uniform per-group asymmetric PTQ to all
    nn.Linear weight matrices.

    Args:
        model:      FP16/FP32 base model (will NOT be modified in place).
        bits:       Quantization bit-width (2, 4, or 8).
        group_size: Number of weights per quantization group.
        verbose:    Show tqdm progress bar.

    Returns:
        (quantized_model, size_mb)
        quantized_model: Deep copy with dequantized weights.
        size_mb:         Estimated compressed size in megabytes.
    """
    q_model = copy.deepcopy(model)
    q_model.eval()

    linear_modules = [
        (name, module)
        for name, module in q_model.named_modules()
        if is_linear_like(module)
    ]

    iterator = tqdm(linear_modules, desc=f"Uniform PTQ INT{bits}", leave=False) if verbose else linear_modules

    with torch.no_grad():
        for name, module in iterator:
            W = get_weight_2d(module)  # always [out, in]
            W_q = quantize_weight(W, bits=bits, group_size=group_size)
            set_weight_2d(module, W_q)  # writes back, transposing Conv1D if needed

    size_mb = compute_model_size_mb(q_model, linear_bits=bits, group_size=group_size)
    return q_model, size_mb
