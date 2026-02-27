"""
BitSmith Phase 3 — Importance Scoring

Calibration-driven importance scoring for attention heads; weight-based
scoring for MLP neurons.

Head importance  (calibration-based)
  hook on c_attn output → extract V segment → mean |V[:, h, :]| per head
  Rationale: a head with near-zero V output contributes nothing to the
  residual stream regardless of its Q/K attention pattern.

Neuron importance  (weight-based, no calibration needed)
  importance(k) = ||c_fc_weight[:, k]||₂ × ||c_proj_weight[k, :]||₂
  Rationale: the product of the input-side and output-side L2 norms upper-
  bounds each neuron's contribution to the residual stream.  Calibration-
  based metrics (mean |gelu|) fail for GPT-2 because specialized neurons
  that rarely activate on short calibration data still carry large c_proj
  weights and matter on the test distribution.
"""

import torch
import torch.nn as nn
from tqdm import tqdm


# ─────────────────────────────────────────────────────────────────────────────
# Head importance hook
# ─────────────────────────────────────────────────────────────────────────────

class _HeadActHook:
    """
    Forward hook on GPT2Attention.c_attn.

    c_attn output: [batch, seq, 3 * d_model]
    We extract the V segment (last d_model columns), reshape to
    [batch, seq, n_heads, head_dim], and accumulate mean absolute value
    per head across calibration samples.
    """

    def __init__(self, n_heads: int, head_dim: int) -> None:
        self.n_heads = n_heads
        self.head_dim = head_dim
        self.score_sum: torch.Tensor | None = None
        self.n_samples: int = 0

    def __call__(self, module: nn.Module, inp: tuple, out: torch.Tensor) -> None:
        # out: [batch, seq, 3 * d_model]
        d_model = self.n_heads * self.head_dim
        v = out.detach().float()[:, :, 2 * d_model:]          # [B, S, d_model]
        v = v.reshape(v.shape[0], v.shape[1], self.n_heads, self.head_dim)
        # mean absolute value per head: average over batch, seq, head_dim
        batch_score = v.abs().mean(dim=(0, 1, 3))              # [n_heads]

        if self.score_sum is None:
            self.score_sum = batch_score
        else:
            self.score_sum = self.score_sum + batch_score
        self.n_samples += 1

    @property
    def scores(self) -> torch.Tensor:
        if self.score_sum is None or self.n_samples == 0:
            raise RuntimeError("No activations collected.")
        return self.score_sum / self.n_samples


# ─────────────────────────────────────────────────────────────────────────────
# Public API
# ─────────────────────────────────────────────────────────────────────────────

def compute_importance(
    model: nn.Module,
    calib_data: list,
    verbose: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Return per-head and per-neuron importance scores.

    Head scores are calibration-driven (forward-hook on c_attn).
    Neuron scores are weight-based and require no calibration:
      importance(k) = ||c_fc_weight[:, k]||₂ × ||c_proj_weight[k, :]||₂

    Parameters
    ----------
    model      : GPT2LMHeadModel (eval mode, on its target device)
    calib_data : list of [1, seq_len] token-id tensors
    verbose    : show tqdm progress bar

    Returns
    -------
    head_scores   : FloatTensor[n_layers, n_heads]  – higher = more important
    neuron_scores : FloatTensor[n_layers, intermediate_size]  – higher = more important
    """
    cfg      = model.config
    n_layers = cfg.n_layer
    n_heads  = cfg.n_head
    head_dim = cfg.n_embd // n_heads

    # ── Head scoring via calibration hooks ────────────────────────────────────
    head_hooks: list[_HeadActHook] = []
    handles = []

    for block in model.transformer.h:
        hh = _HeadActHook(n_heads, head_dim)
        head_hooks.append(hh)
        handles.append(block.attn.c_attn.register_forward_hook(hh))

    model.eval()
    with torch.no_grad():
        for batch in tqdm(calib_data, desc="Importance calibration", disable=not verbose):
            model(batch)

    for h in handles:
        h.remove()

    head_scores = torch.stack([hh.scores for hh in head_hooks], dim=0)  # [L, H]

    # ── Neuron scoring via weight magnitudes (no calibration needed) ──────────
    # importance(k) = ||c_fc_weight[:, k]||₂ × ||c_proj_weight[k, :]||₂
    # This upper-bounds the neuron's contribution to the residual stream and
    # avoids the calibration-bias problem (specialized neurons that rarely
    # fire on short calibration data still get large weight-product scores).
    neuron_scores = torch.stack([
        block.mlp.c_fc.weight.detach().float().norm(dim=0)     # [I] – column norms
        * block.mlp.c_proj.weight.detach().float().norm(dim=1)  # [I] – row norms
        for block in model.transformer.h
    ], dim=0).cpu()  # [L, I]

    return head_scores, neuron_scores
