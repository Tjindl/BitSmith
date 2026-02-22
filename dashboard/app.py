"""
BitSmith Phase 1 — Quantization Trade-off Dashboard

Run:
    streamlit run dashboard/app.py

Layout:
  Sidebar  : method & bit-width filters
  Panel 1  : Pareto scatter — Model Size (MB) vs Perplexity
  Panel 2  : Side-by-side bar charts — size reduction % & perplexity degradation %
  Panel 3  : Sortable results table with per-bit-width best-method highlight
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# ─────────────────────────────────────────────────────────────────────────────
# Config
# ─────────────────────────────────────────────────────────────────────────────

RESULTS_PATH = Path(__file__).parent.parent / "results" / "benchmark_results.json"

METHOD_COLORS: dict[str, str] = {
    "FP16 (baseline)": "#636EFA",
    "UNIFORM": "#EF553B",
    "AWQ": "#00CC96",
}

PAGE_TITLE = "BitSmith — Quantization Trade-off Dashboard"
PAGE_ICON = "⚡"

# ─────────────────────────────────────────────────────────────────────────────
# Data loading
# ─────────────────────────────────────────────────────────────────────────────

@st.cache_data(show_spinner=False)
def load_results() -> pd.DataFrame:
    if not RESULTS_PATH.exists():
        return pd.DataFrame()
    with open(RESULTS_PATH) as f:
        raw = json.load(f)
    df = pd.DataFrame(raw)
    # Derive a clean method family column (UNIFORM / AWQ / FP16)
    df["method_family"] = df["method"].apply(_family)
    return df


def _family(method_str: str) -> str:
    s = method_str.upper()
    if "UNIFORM" in s:
        return "UNIFORM"
    if "AWQ" in s:
        return "AWQ"
    return "FP16 (baseline)"


def _color(family: str) -> str:
    return METHOD_COLORS.get(family, "#AB63FA")


def _pareto_frontier(df: pd.DataFrame) -> pd.DataFrame:
    """Return the Pareto-optimal rows (min PPL for a given size_mb)."""
    df_s = df.sort_values("size_mb").reset_index(drop=True)
    pareto = []
    best_ppl = math.inf
    for _, row in df_s.iterrows():
        if row["perplexity"] < best_ppl:
            best_ppl = row["perplexity"]
            pareto.append(row)
    return pd.DataFrame(pareto)


# ─────────────────────────────────────────────────────────────────────────────
# Page setup
# ─────────────────────────────────────────────────────────────────────────────

st.set_page_config(page_title=PAGE_TITLE, page_icon=PAGE_ICON, layout="wide")

st.title(f"{PAGE_ICON} {PAGE_TITLE}")
st.caption(
    "GPT-2 Small (124 M params) · WikiText-2 perplexity · "
    "Per-group asymmetric quantization (group_size = 128)"
)

# ─────────────────────────────────────────────────────────────────────────────
# Load data
# ─────────────────────────────────────────────────────────────────────────────

df_full = load_results()

if df_full.empty:
    st.warning(
        "No benchmark results found. "
        "Run **`python scripts/run_benchmark.py`** first to generate data."
    )
    st.stop()

# ─────────────────────────────────────────────────────────────────────────────
# Sidebar filters
# ─────────────────────────────────────────────────────────────────────────────

with st.sidebar:
    st.header("Filters")

    all_families = sorted(df_full["method_family"].unique().tolist())
    selected_families = st.multiselect(
        "Method",
        options=all_families,
        default=all_families,
    )

    all_bits = sorted(df_full["bits"].unique().tolist())
    selected_bits = st.multiselect(
        "Bit-width",
        options=all_bits,
        default=all_bits,
        format_func=lambda b: f"INT{b}" if b < 16 else "FP16",
    )

    st.divider()
    st.markdown("**Metric thresholds**")
    max_ppl = st.slider(
        "Max perplexity",
        min_value=int(df_full["perplexity"].min()),
        max_value=min(int(df_full["perplexity"].max()) + 50, 9999),
        value=min(int(df_full["perplexity"].max()) + 50, 9999),
    )

# Apply filters
df = df_full[
    df_full["method_family"].isin(selected_families)
    & df_full["bits"].isin(selected_bits)
    & (df_full["perplexity"] <= max_ppl)
].copy()

if df.empty:
    st.warning("No data matches the current filters.")
    st.stop()

# ─────────────────────────────────────────────────────────────────────────────
# Summary KPIs
# ─────────────────────────────────────────────────────────────────────────────

baseline_row = df_full[df_full["bits"] == 16].iloc[0]
best_row = df.loc[df["perplexity"].idxmin()]

col1, col2, col3, col4 = st.columns(4)
col1.metric("FP16 Baseline PPL", f"{baseline_row['perplexity']:.1f}")
col2.metric("FP16 Size", f"{baseline_row['size_mb']:.0f} MB")
col3.metric(
    "Best Quantized PPL",
    f"{best_row['perplexity']:.1f}",
    delta=f"+{best_row['ppl_degradation_pct']:.1f}% vs FP16",
    delta_color="inverse",
)
col4.metric(
    "Best Size",
    f"{df['size_mb'].min():.0f} MB",
    delta=f"-{df['size_reduction_pct'].max():.1f}% vs FP16",
)

st.divider()

# ─────────────────────────────────────────────────────────────────────────────
# Panel 1: Pareto Scatter
# ─────────────────────────────────────────────────────────────────────────────

st.subheader("Model Size vs Perplexity — Pareto Trade-off")

fig_scatter = go.Figure()

for family in df["method_family"].unique():
    subset = df[df["method_family"] == family].sort_values("bits", ascending=False)
    color = _color(family)

    fig_scatter.add_trace(
        go.Scatter(
            x=subset["size_mb"],
            y=subset["perplexity"],
            mode="markers+text",
            name=family,
            text=subset["method"],
            textposition="top center",
            marker=dict(
                size=subset["bits"].apply(lambda b: max(8, 32 - b * 2)),
                color=color,
                line=dict(width=1.5, color="white"),
                opacity=0.85,
            ),
            hovertemplate=(
                "<b>%{text}</b><br>"
                "Size: %{x:.1f} MB<br>"
                "PPL: %{y:.2f}<br>"
                "<extra></extra>"
            ),
        )
    )

# Add Pareto frontier line
pareto_df = _pareto_frontier(df)
if len(pareto_df) > 1:
    pareto_df_sorted = pareto_df.sort_values("size_mb")
    fig_scatter.add_trace(
        go.Scatter(
            x=pareto_df_sorted["size_mb"],
            y=pareto_df_sorted["perplexity"],
            mode="lines",
            name="Pareto frontier",
            line=dict(color="rgba(100,100,100,0.4)", dash="dot", width=2),
            showlegend=True,
        )
    )

fig_scatter.update_layout(
    xaxis_title="Compressed Model Size (MB)",
    yaxis_title="Perplexity (lower is better ↓)",
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    height=500,
    margin=dict(t=40, b=40, l=60, r=20),
    plot_bgcolor="rgba(0,0,0,0)",
    paper_bgcolor="rgba(0,0,0,0)",
)
fig_scatter.update_xaxes(showgrid=True, gridcolor="rgba(128,128,128,0.15)")
fig_scatter.update_yaxes(
    showgrid=True,
    gridcolor="rgba(128,128,128,0.15)",
    # Log scale so INT2 collapse doesn't squash all interesting points
    type="log",
    title_text="Perplexity — log scale (lower is better ↓)",
)

st.plotly_chart(fig_scatter, use_container_width=True)

st.caption(
    "Bubble size encodes bit-width (larger = higher bits). "
    "The dotted line shows the Pareto frontier (best size for a given perplexity)."
)

st.divider()

# ─────────────────────────────────────────────────────────────────────────────
# Panel 2: Bar charts — size reduction & PPL degradation
# ─────────────────────────────────────────────────────────────────────────────

st.subheader("Size Reduction & Perplexity Degradation vs FP16 Baseline")

# Exclude FP16 from bar charts (delta is always 0)
df_quant = df[df["bits"] < 16].copy()
df_quant["bits_label"] = df_quant["bits"].apply(lambda b: f"INT{b}")

# Log-scale PPL degradation so INT8 bars aren't invisible next to INT2 collapse.
# Add 1 so that 0% stays at 0 on the log axis (log(1) = 0).
df_quant["ppl_deg_log"] = (df_quant["ppl_degradation_pct"].clip(lower=0) + 1).apply(math.log10)

col_a, col_b = st.columns(2)

with col_a:
    fig_size = px.bar(
        df_quant,
        x="bits_label",
        y="size_reduction_pct",
        color="method_family",
        barmode="group",
        color_discrete_map=METHOD_COLORS,
        labels={
            "bits_label": "Bit-width",
            "size_reduction_pct": "Size Reduction (%)",
            "method_family": "Method",
        },
        title="Size Reduction vs FP16 (higher is better ↑)",
    )
    fig_size.update_layout(
        height=380,
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        legend=dict(orientation="h", y=-0.25),
    )
    fig_size.update_xaxes(showgrid=False)
    fig_size.update_yaxes(showgrid=True, gridcolor="rgba(128,128,128,0.15)")
    st.plotly_chart(fig_size, use_container_width=True)

with col_b:
    fig_ppl = px.bar(
        df_quant,
        x="bits_label",
        y="ppl_deg_log",
        color="method_family",
        barmode="group",
        color_discrete_map=METHOD_COLORS,
        custom_data=["ppl_degradation_pct"],
        labels={
            "bits_label": "Bit-width",
            "ppl_deg_log": "PPL Degradation — log₁₀(1 + %)",
            "method_family": "Method",
        },
        title="Perplexity Degradation vs FP16 — log scale (lower is better ↓)",
    )
    fig_ppl.update_traces(
        hovertemplate="<b>%{x}</b><br>PPL degradation: %{customdata[0]:,.1f}%<extra></extra>"
    )
    fig_ppl.update_layout(
        height=380,
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        legend=dict(orientation="h", y=-0.25),
    )
    fig_ppl.update_xaxes(showgrid=False)
    fig_ppl.update_yaxes(showgrid=True, gridcolor="rgba(128,128,128,0.15)")
    st.plotly_chart(fig_ppl, use_container_width=True)

st.divider()

# ─────────────────────────────────────────────────────────────────────────────
# Panel 3: Results table
# ─────────────────────────────────────────────────────────────────────────────

st.subheader("Full Results Table")

# Best method per bit-width (lowest perplexity among quantized only)
best_per_bit: dict[int, str] = {}
for bits_val, grp in df[df["bits"] < 16].groupby("bits"):
    best_per_bit[int(bits_val)] = grp.loc[grp["perplexity"].idxmin(), "method"]

display_df = df[
    ["method", "bits", "perplexity", "size_mb", "size_reduction_pct", "ppl_degradation_pct", "elapsed_s"]
].copy()
display_df.columns = [
    "Method", "Bits", "Perplexity ↓", "Size (MB)", "Size Reduction %", "PPL Degradation %", "Time (s)"
]
display_df = display_df.sort_values(["Bits", "Perplexity ↓"], ascending=[False, True])

def _highlight_best(row: pd.Series) -> list[str]:
    bits_val = int(row["Bits"])
    if row["Method"] in best_per_bit.get(bits_val, ""):
        return ["background-color: rgba(0, 204, 150, 0.15)"] * len(row)
    return [""] * len(row)

styled = (
    display_df.style
    .apply(_highlight_best, axis=1)
    .format({
        "Perplexity ↓": "{:.2f}",
        "Size (MB)": "{:.1f}",
        "Size Reduction %": "{:.1f}%",
        "PPL Degradation %": "{:.1f}%",
        "Time (s)": "{:.0f}",
    })
)

st.dataframe(styled, use_container_width=True, height=350)
st.caption("Highlighted rows = best method (lowest perplexity) at each bit-width.")

st.divider()

# ─────────────────────────────────────────────────────────────────────────────
# AWQ vs Uniform comparison (if both present)
# ─────────────────────────────────────────────────────────────────────────────

has_uniform = "UNIFORM" in df["method_family"].values
has_awq = "AWQ" in df["method_family"].values

if has_uniform and has_awq:
    st.subheader("AWQ vs Uniform PTQ — Perplexity Gap")

    uniform_df = df[df["method_family"] == "UNIFORM"][["bits", "perplexity"]].rename(
        columns={"perplexity": "Uniform PPL"}
    )
    awq_df = df[df["method_family"] == "AWQ"][["bits", "perplexity"]].rename(
        columns={"perplexity": "AWQ PPL"}
    )
    gap_df = uniform_df.merge(awq_df, on="bits", how="inner")
    gap_df["PPL Gap (Uniform − AWQ)"] = gap_df["Uniform PPL"] - gap_df["AWQ PPL"]
    gap_df["bits_label"] = gap_df["bits"].apply(lambda b: f"INT{b}")

    fig_gap = px.bar(
        gap_df,
        x="bits_label",
        y="PPL Gap (Uniform − AWQ)",
        color_discrete_sequence=["#00CC96"],
        labels={"bits_label": "Bit-width"},
        title="PPL reduction from AWQ vs Uniform (positive = AWQ is better)",
    )
    fig_gap.update_layout(
        height=320,
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
    )
    fig_gap.add_hline(y=0, line_dash="dot", line_color="gray")
    st.plotly_chart(fig_gap, use_container_width=True)
    st.caption("At lower bit-widths (INT4, INT2), AWQ's activation-aware scaling should give a larger gain.")

# ─────────────────────────────────────────────────────────────────────────────
# Footer
# ─────────────────────────────────────────────────────────────────────────────

st.markdown("---")
st.markdown(
    "<div style='text-align:center; color: gray; font-size: 0.8em;'>"
    "BitSmith · Phase 1 · GPT-2 Small · WikiText-2 · "
    "Uniform PTQ & AWQ · Per-group asymmetric quantization"
    "</div>",
    unsafe_allow_html=True,
)
