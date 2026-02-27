"""
BitSmith Phase 3 — Transformer as a Directed Graph

Models the information flow in a GPT-2 transformer as a compact NetworkX DiGraph.
The graph uses coarse-grained nodes (one per attention head, one per MLP layer block)
to keep the edge count tractable, then uses a pure-Python PageRank implementation to
find structural bottlenecks without requiring scipy.

Graph structure
---------------
  "embed"            → source (embedding output)
  "head_L{i}_H{j}"  → attention head j in layer i
  "mlp_L{i}"        → entire MLP block of layer i (represents all neurons collectively)
  "output"           → sink (final logit projection)

Edge semantics (directed):
  embed → head_L0_H{j}      : embeddings feed first-layer attention
  head_Li_H{j} → mlp_Li     : attention output (via residual) feeds same-layer MLP
  mlp_Li → head_L{i+1}_H{j} : MLP output feeds next-layer attention
  head_Llast_H{j} → output  : last-layer heads feed logit projection
  mlp_Llast → output         : last-layer MLP feeds logit projection

For neuron pruning we don't need the graph (neurons within a layer are independent
accumulators), so neurons_to_prune is decided by raw importance ranking alone.
PageRank is used only to identify structurally critical attention heads.
"""

import networkx as nx
import torch


# ─────────────────────────────────────────────────────────────────────────────
# Pure-Python PageRank (avoids scipy dependency)
# ─────────────────────────────────────────────────────────────────────────────

def _pagerank_pure(G: nx.DiGraph, alpha: float = 0.85, max_iter: int = 100, tol: float = 1e-6) -> dict:
    """
    Simple power-iteration PageRank.  Does not require scipy.
    Returns dict {node: rank (float)}, normalised so sum == 1.
    """
    nodes = list(G.nodes())
    N = len(nodes)
    if N == 0:
        return {}

    idx  = {n: i for i, n in enumerate(nodes)}
    rank = {n: 1.0 / N for n in nodes}

    # Precompute out-weights per node
    out_weight: dict[str, float] = {}
    for n in nodes:
        w = sum(d.get("weight", 1.0) for _, _, d in G.out_edges(n, data=True))
        out_weight[n] = w if w > 0 else 1.0  # avoid division by zero

    for _ in range(max_iter):
        new_rank: dict[str, float] = {n: (1 - alpha) / N for n in nodes}
        for n in nodes:
            for pred, _, data in G.in_edges(n, data=True):
                edge_w = data.get("weight", 1.0)
                new_rank[n] += alpha * rank[pred] * (edge_w / out_weight[pred])
        # Check convergence
        diff = sum(abs(new_rank[n] - rank[n]) for n in nodes)
        rank = new_rank
        if diff < tol:
            break

    return rank


# ─────────────────────────────────────────────────────────────────────────────
# Graph construction
# ─────────────────────────────────────────────────────────────────────────────

def build_transformer_graph(
    head_scores: torch.Tensor,
    neuron_scores: torch.Tensor,
) -> nx.DiGraph:
    """
    Build a compact weighted DiGraph from importance scores.

    Nodes:
      "embed"           — importance 1.0 (source)
      "head_L{i}_H{j}" — importance = head_scores[i, j]
      "mlp_L{i}"        — importance = mean(neuron_scores[i])
      "output"          — importance 1.0 (sink)

    Edge weight = source node importance.

    Parameters
    ----------
    head_scores   : FloatTensor[n_layers, n_heads]
    neuron_scores : FloatTensor[n_layers, intermediate_size]

    Returns
    -------
    nx.DiGraph
    """
    n_layers, n_heads = head_scores.shape

    G = nx.DiGraph()

    # ── Source and sink ───────────────────────────────────────────────────────
    G.add_node("embed",  importance=1.0)
    G.add_node("output", importance=1.0)

    # ── Head and MLP-block nodes ──────────────────────────────────────────────
    for i in range(n_layers):
        mlp_imp = neuron_scores[i].mean().item()
        G.add_node(f"mlp_L{i}", importance=mlp_imp, layer=i)

        for j in range(n_heads):
            imp = head_scores[i, j].item()
            G.add_node(f"head_L{i}_H{j}", importance=imp, layer=i, head=j)

    # ── Edges ─────────────────────────────────────────────────────────────────
    # embed → first-layer heads
    for j in range(n_heads):
        dst = f"head_L0_H{j}"
        G.add_edge("embed", dst, weight=G.nodes[dst]["importance"])

    for i in range(n_layers):
        mlp_node = f"mlp_L{i}"
        mlp_imp  = G.nodes[mlp_node]["importance"]

        # heads[i] → mlp[i]  (attn feeds same-layer MLP via residual)
        for j in range(n_heads):
            h_node = f"head_L{i}_H{j}"
            G.add_edge(h_node, mlp_node, weight=G.nodes[h_node]["importance"])

        if i < n_layers - 1:
            # mlp[i] → heads[i+1]  (MLP output flows into next layer attention)
            for j in range(n_heads):
                dst = f"head_L{i+1}_H{j}"
                G.add_edge(mlp_node, dst, weight=mlp_imp)
        else:
            # Last layer → output
            G.add_edge(mlp_node, "output", weight=mlp_imp)
            for j in range(n_heads):
                h_node = f"head_L{i}_H{j}"
                G.add_edge(h_node, "output", weight=G.nodes[h_node]["importance"])

    return G


# ─────────────────────────────────────────────────────────────────────────────
# Pruning decision
# ─────────────────────────────────────────────────────────────────────────────

def identify_prunable_units(
    G: nx.DiGraph,
    head_scores: torch.Tensor,
    neuron_scores: torch.Tensor,
    head_ratio: float,
    neuron_ratio: float,
) -> tuple[dict, dict]:
    """
    Decide which heads and neurons to prune.

    Head pruning strategy
    ---------------------
    1. Rank all head nodes globally by importance score (ascending).
    2. Select bottom `head_ratio` fraction as candidates.
    3. PageRank safety filter: if a head's PageRank > 2 × mean head PageRank,
       it is a structural bottleneck — remove it from the prune list.

    Neuron pruning strategy
    -----------------------
    Neurons within each MLP layer are independent (no cross-layer coupling within
    the MLP itself), so we simply rank them globally by importance and prune the
    bottom `neuron_ratio` fraction.  No graph filtering needed.

    Parameters
    ----------
    G             : DiGraph from build_transformer_graph()
    head_scores   : FloatTensor[n_layers, n_heads]
    neuron_scores : FloatTensor[n_layers, intermediate_size]
    head_ratio    : float in [0, 1)
    neuron_ratio  : float in [0, 1)

    Returns
    -------
    heads_to_prune   : dict[layer_i (int) → set of head indices]
    neurons_to_prune : dict[layer_i (int) → set of neuron indices]
    """
    n_layers, n_heads    = head_scores.shape
    _,         n_neurons = neuron_scores.shape

    # ── PageRank on the compact graph (pure Python, no scipy) ─────────────────
    pr = _pagerank_pure(G)

    head_pr_values = [
        pr.get(f"head_L{i}_H{j}", 0.0)
        for i in range(n_layers)
        for j in range(n_heads)
    ]
    mean_head_pr             = sum(head_pr_values) / max(len(head_pr_values), 1)
    bottleneck_threshold_head = 2.0 * mean_head_pr

    # ── Global head ranking with per-layer cap ────────────────────────────────
    # Heads are ranked globally by V-output importance so that the least-useful
    # heads across all layers are identified first.  A per-layer cap ensures no
    # single layer loses more than head_ratio of its heads (otherwise early
    # layers with lower mean V magnitude would be catastrophically over-pruned).
    # The PageRank safety filter additionally protects structurally critical heads.
    all_heads = [
        (head_scores[i, j].item(), i, j)
        for i in range(n_layers)
        for j in range(n_heads)
    ]
    all_heads.sort(key=lambda x: x[0])  # ascending: lowest = prune first

    n_prune_heads      = int(round(len(all_heads) * head_ratio))
    cap_per_layer_head = max(0, min(int(round(n_heads * head_ratio)), n_heads - 1))
    heads_to_prune: dict[int, set] = {}
    heads_kept:     dict[int, int] = {i: n_heads for i in range(n_layers)}
    heads_pruned:   dict[int, int] = {i: 0       for i in range(n_layers)}

    for score, i, j in all_heads[:n_prune_heads]:
        node = f"head_L{i}_H{j}"
        if pr.get(node, 0.0) > bottleneck_threshold_head:
            continue  # structurally critical — skip
        if heads_kept[i] <= 1:
            continue  # must keep at least 1 head per layer
        if heads_pruned[i] >= cap_per_layer_head:
            continue  # per-layer cap reached
        heads_to_prune.setdefault(i, set()).add(j)
        heads_kept[i]   -= 1
        heads_pruned[i] += 1

    # ── Per-layer neuron ranking ───────────────────────────────────────────────
    # Importance scores are NOT comparable across layers (early-layer neurons
    # tend to have lower absolute scores than later layers regardless of their
    # functional importance).  Ranking globally would concentrate all pruning
    # in the first few layers.  Instead we rank within each layer and prune the
    # bottom neuron_ratio fraction independently per layer.
    n_prune_per_layer = max(0, int(round(n_neurons * neuron_ratio)))
    neurons_to_prune: dict[int, set] = {}

    for i in range(n_layers):
        layer_scores = [(neuron_scores[i, k].item(), k) for k in range(n_neurons)]
        layer_scores.sort(key=lambda x: x[0])  # ascending: lowest = prune first
        n_keep = n_neurons - n_prune_per_layer
        if n_keep < 1:
            n_keep = 1
        prune_set = {k for _, k in layer_scores[:n_neurons - n_keep]}
        if prune_set:
            neurons_to_prune[i] = prune_set

    return heads_to_prune, neurons_to_prune
