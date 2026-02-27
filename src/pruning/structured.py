"""
BitSmith Phase 3 — Structured Pruning

Physically removes rows and columns from GPT-2 weight matrices to reduce
model size and inference FLOP count.  Unlike unstructured pruning (zeroing
individual weights), every element removed here corresponds to a real
reduction in memory and arithmetic.

Two kinds of pruning
--------------------
prune_attention_heads(model, heads_to_prune_by_layer)
  - Slices c_attn columns (Q/K/V segments) and c_proj rows.
  - Updates block.attn.num_heads and split_size so GPT2Attention.forward()
    works unchanged.

prune_mlp_neurons(model, neurons_to_prune_by_layer)
  - Slices c_fc output columns and c_proj input rows.
  - GPT2MLP.forward() is `h=act(c_fc(x)); out=c_proj(h)` — no patching needed.

Public API
----------
apply_structured_pruning(model, calib_data, head_ratio, neuron_ratio, verbose)
  Full pipeline: importance scoring → graph analysis → physical pruning.
  Returns (pruned_model, stats).
"""

import copy
import torch
import torch.nn as nn

from .importance import compute_importance
from .graph import build_transformer_graph, identify_prunable_units
from ..quantization.base import compute_model_size_mb


# ─────────────────────────────────────────────────────────────────────────────
# Low-level pruning functions
# ─────────────────────────────────────────────────────────────────────────────

def prune_attention_heads(
    model: nn.Module,
    heads_to_prune_by_layer: dict,
) -> int:
    """
    Physically remove attention heads by resizing c_attn and c_proj weights.

    Parameters
    ----------
    model                  : GPT2LMHeadModel (modified in-place)
    heads_to_prune_by_layer: dict[layer_i → set/list of head indices]

    Returns
    -------
    Total number of heads pruned across all layers.
    """
    cfg      = model.config
    head_dim = cfg.n_embd // cfg.n_head   # 64 for GPT-2 small
    d        = cfg.n_embd                 # 768

    total_pruned = 0

    for i, block in enumerate(model.transformer.h):
        prune_set = set(heads_to_prune_by_layer.get(i, []))
        if not prune_set:
            continue

        n_heads = block.attn.num_heads
        keep    = sorted(h for h in range(n_heads) if h not in prune_set)
        n_keep  = len(keep)

        if n_keep == 0:
            raise ValueError(
                f"Layer {i}: all heads selected for pruning — at least 1 must remain."
            )

        # ── c_attn weight: Conv1D stores [in, out] = [d_model, 3*d_model] ──
        # Q columns: [h*head_dim, (h+1)*head_dim) for h in keep
        # K columns: [d + h*head_dim, ...) for h in keep
        # V columns: [2d + h*head_dim, ...) for h in keep
        q_cols = [h * head_dim + o for h in keep for o in range(head_dim)]
        k_cols = [d + h * head_dim + o for h in keep for o in range(head_dim)]
        v_cols = [2 * d + h * head_dim + o for h in keep for o in range(head_dim)]
        keep_cols = q_cols + k_cols + v_cols  # 3 * n_keep * head_dim

        W_ca = block.attn.c_attn.weight  # [d_model, 3*d_model]
        block.attn.c_attn.weight = nn.Parameter(W_ca[:, keep_cols])

        if block.attn.c_attn.bias is not None:
            b_ca = block.attn.c_attn.bias  # [3*d_model]
            block.attn.c_attn.bias = nn.Parameter(b_ca[keep_cols])

        # ── c_proj weight: Conv1D [d_model, d_model] = [attn_out_dim, d_model]
        # Input to c_proj is the concatenation of all head outputs: [n_heads*head_dim]
        proj_rows = [h * head_dim + o for h in keep for o in range(head_dim)]
        W_cp = block.attn.c_proj.weight  # [d_model, d_model]
        block.attn.c_proj.weight = nn.Parameter(W_cp[proj_rows, :])
        # c_proj.bias is [d_model] — residual stream width unchanged, no slice needed

        # ── Patch GPT2Attention so forward() uses updated dimensions ──────────
        block.attn.num_heads  = n_keep
        block.attn.split_size = n_keep * head_dim
        # Conv1D stores nf (output features) and uses it in the view() call inside forward().
        # Update after resizing the weight tensor.
        block.attn.c_attn.nf = 3 * n_keep * head_dim

        total_pruned += len(prune_set)

    return total_pruned


def prune_mlp_neurons(
    model: nn.Module,
    neurons_to_prune_by_layer: dict,
) -> int:
    """
    Physically remove MLP neurons by resizing c_fc and c_proj weights.

    Parameters
    ----------
    model                      : GPT2LMHeadModel (modified in-place)
    neurons_to_prune_by_layer  : dict[layer_i → set/list of neuron indices]

    Returns
    -------
    Total number of neurons pruned across all layers.
    """
    total_pruned = 0

    for i, block in enumerate(model.transformer.h):
        prune_set = set(neurons_to_prune_by_layer.get(i, []))
        if not prune_set:
            continue

        n_inter = block.mlp.c_fc.weight.shape[1]  # 3072 for GPT-2 small
        keep    = [k for k in range(n_inter) if k not in prune_set]
        n_keep  = len(keep)

        if n_keep == 0:
            raise ValueError(
                f"Layer {i}: all MLP neurons selected for pruning — at least 1 must remain."
            )

        # ── c_fc Conv1D weight: [d_model, n_inter] → keep output columns ─────
        block.mlp.c_fc.weight = nn.Parameter(block.mlp.c_fc.weight[:, keep])
        if block.mlp.c_fc.bias is not None:
            block.mlp.c_fc.bias = nn.Parameter(block.mlp.c_fc.bias[keep])
        # Conv1D uses self.nf in the view() call; update to match new weight shape.
        block.mlp.c_fc.nf = n_keep

        # ── c_proj Conv1D weight: [n_inter, d_model] → keep input rows ───────
        block.mlp.c_proj.weight = nn.Parameter(block.mlp.c_proj.weight[keep, :])
        # c_proj.bias is [d_model] — unchanged
        # c_proj.nf is still d_model (output dim unchanged)

        total_pruned += len(prune_set)

    return total_pruned


# ─────────────────────────────────────────────────────────────────────────────
# Public API
# ─────────────────────────────────────────────────────────────────────────────

def apply_structured_pruning(
    model: nn.Module,
    calib_data: list,
    head_ratio: float = 0.3,
    neuron_ratio: float = 0.3,
    verbose: bool = False,
) -> tuple:
    """
    Full structured pruning pipeline.

    1. Compute importance scores via calibration hooks.
    2. Build NetworkX DiGraph of the transformer.
    3. Use graph analysis (importance + PageRank) to select units to prune.
    4. Deep-copy the model and physically remove selected heads/neurons.

    Parameters
    ----------
    model        : GPT2LMHeadModel (eval mode)
    calib_data   : list of [1, seq_len] token-id tensors
    head_ratio   : fraction of attention heads to prune globally (0 = none)
    neuron_ratio : fraction of MLP neurons to prune globally (0 = none)
    verbose      : show progress bars and pruning summary

    Returns
    -------
    (pruned_model, stats)
    pruned_model : deep copy with resized weight tensors, ready for eval
    stats        : dict with keys n_heads_pruned, n_neurons_pruned, size_mb_estimate,
                   heads_to_prune (by layer), neurons_to_prune (by layer)
    """
    if verbose:
        cfg = model.config
        print(
            f"[pruning] Model: {cfg.n_layer} layers, "
            f"{cfg.n_head} heads, d_model={cfg.n_embd}"
        )
        print(
            f"[pruning] head_ratio={head_ratio:.0%}  "
            f"neuron_ratio={neuron_ratio:.0%}"
        )

    # ── Step 1: Importance scoring ─────────────────────────────────────────────
    if verbose:
        print(f"[pruning] Running calibration ({len(calib_data)} sequences) ...")
    head_scores, neuron_scores = compute_importance(
        model, calib_data, verbose=verbose
    )

    # ── Step 2: Build transformer graph ───────────────────────────────────────
    if verbose:
        print("[pruning] Building transformer graph ...")
    G = build_transformer_graph(head_scores, neuron_scores)

    # ── Step 3: Select units to prune ─────────────────────────────────────────
    heads_to_prune, neurons_to_prune = identify_prunable_units(
        G, head_scores, neuron_scores, head_ratio, neuron_ratio
    )

    if verbose:
        n_h = sum(len(v) for v in heads_to_prune.values())
        n_n = sum(len(v) for v in neurons_to_prune.values())
        print(f"[pruning] Pruning {n_h} heads, {n_n} neurons")

    # ── Step 4: Apply pruning on a deep copy ──────────────────────────────────
    pruned_model = copy.deepcopy(model)
    pruned_model.eval()

    n_heads_pruned   = prune_attention_heads(pruned_model, heads_to_prune)
    n_neurons_pruned = prune_mlp_neurons(pruned_model, neurons_to_prune)

    # Size estimate (linear layers at 16-bit equivalent for the pruned parameters)
    size_mb = compute_model_size_mb(pruned_model, linear_bits=16)

    stats = {
        "n_heads_pruned":    n_heads_pruned,
        "n_neurons_pruned":  n_neurons_pruned,
        "size_mb_estimate":  size_mb,
        "heads_to_prune":    heads_to_prune,
        "neurons_to_prune":  neurons_to_prune,
        "head_scores":       head_scores,
        "neuron_scores":     neuron_scores,
    }

    if verbose:
        print(
            f"[pruning] Done.  "
            f"Heads pruned: {n_heads_pruned}  "
            f"Neurons pruned: {n_neurons_pruned}  "
            f"Estimated size: {size_mb:.1f} MB (FP16 equiv)"
        )

    return pruned_model, stats
