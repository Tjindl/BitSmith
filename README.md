# BitSmith

> **Phase 1 — Post-Training Quantization Research Tool**

Compress large language models without retraining by quantizing weights to lower bit-widths. BitSmith implements two methods — **Uniform PTQ** and **AWQ** — and ships a live Streamlit dashboard that visualises the Model Size ↔ Accuracy trade-off across INT2 / INT4 / INT8.

---

## Key Result

| Method | Bits | Size | Perplexity | vs FP16 |
|---|---|---|---|---|
| FP16 baseline | 16 | 248.9 MB | 35.05 | — |
| Uniform PTQ | 8 | 166.6 MB | 35.36 | +0.9% |
| **AWQ** | **8** | **166.6 MB** | **35.13** | **+0.3%** |
| Uniform PTQ | 4 | 124.1 MB | 1,978 | +5,544% |
| **AWQ** | **4** | **124.1 MB** | **188** | **+437%** |
| Uniform PTQ | 2 | 102.9 MB | ~5×10¹⁷ | collapse |
| AWQ | 2 | 102.9 MB | ~98 M | still bad |

**AWQ is ~10× more accurate than Uniform PTQ at INT4** — the activation-aware scaling dramatically protects the weights that matter most.

Model: GPT-2 Small (124 M params) · Dataset: WikiText-2 · Group size: 128

---

## What's Inside

```
BitSmith/
├── src/
│   ├── quantization/
│   │   ├── base.py        # Per-group asymmetric quantization math + Conv1D support
│   │   ├── uniform.py     # Standard PTQ — round-to-nearest on every linear layer
│   │   └── awq.py         # AWQ — calibration hooks, activation stats, α grid search
│   └── benchmark.py       # Orchestrator: loads model/data, runs all combos, saves JSON
├── dashboard/
│   └── app.py             # Streamlit + Plotly dashboard (3 panels)
├── scripts/
│   └── run_benchmark.py   # CLI entry point
├── results/               # benchmark_results.json written here after a run
├── Makefile               # install / benchmark / dashboard / clean
└── requirements.txt
```

---

## Quick Start

```bash
# 1. Clone and enter the repo
git clone <repo-url>
cd BitSmith

# 2. Create and populate the virtual environment
python3 -m venv .venv
make install          # pip install -r requirements.txt into .venv

# 3. Run the full benchmark (~10 min on Apple MPS / ~30 min on CPU)
make benchmark

# Optional: smoke-test with just INT8 uniform first (~2 min)
make benchmark-fast

# 4. Open the dashboard
make dashboard        # → http://localhost:8501
```

Or with the venv activated manually:

```bash
source .venv/bin/activate
python scripts/run_benchmark.py --bits 8 4 2 --methods uniform awq
streamlit run dashboard/app.py
```

### CLI options

```
python scripts/run_benchmark.py --help

  --bits    N [N ...]     bit-widths to test  (default: 8 4 2)
  --methods {uniform,awq} methods to run      (default: uniform awq)
  --output  DIR           output directory    (default: results/)
  --device  {auto,cpu,cuda,mps}               (default: auto)
  --quiet                 suppress progress bars
```

---

## How It Works

### Uniform PTQ

Standard post-training quantization. For every linear layer weight matrix:

1. Split the weight rows into groups of 128 elements (per-group quantization)
2. For each group compute: `scale = (max − min) / (2ᵇ − 1)`, `zero_point = round(−min / scale)`
3. `W_q = clamp(round(W / scale + zp), 0, 2ᵇ−1)` → dequantize back to float for inference

No calibration data needed. Fast but accuracy collapses below INT8.

### AWQ (Activation-aware Weight Quantization)

> Lin et al., 2023 — [arxiv.org/abs/2306.00978](https://arxiv.org/abs/2306.00978)

Not all weights are equally important. Weights that multiply large activations contribute disproportionately to the output — protecting them is worth the extra effort.

**Algorithm:**

1. **Calibration** — run 100 samples from WikiText-2 through the model with forward hooks to record `x_max[c] = mean |activation[:, c]|` per input channel.

2. **Scale search** — for each linear layer, grid-search `α ∈ {0.1, 0.3, 0.5, 0.7, 0.9}`:
   ```
   scales  = x_max ^ α / mean(x_max ^ α)   # per input-channel scaling vector
   W_sc    = W × scales                      # scale columns up before quant
   W_q_sc  = dequant(quant(W_sc))
   W_q     = W_q_sc / scales                 # un-scale after quant
   error   = ‖W_q − W‖_F
   ```
   Pick the `α` that minimises the Frobenius error.

3. **Apply** — replace each layer's weight with `W_q` for the best `α`.

The math compresses to the same bit-width as Uniform PTQ (same storage) but the quantization error lands on the *unimportant* channels instead of being spread uniformly.

### Model Size Estimate

Compressed size is estimated as:
```
weight_bytes        = num_linear_params × bits / 8
scale_overhead      = (num_linear_params / group_size) × 4  # fp16 scale + fp16 zero_point
other_params        = non-linear params × 2                  # embeddings, norms → fp16
size_mb = (weight_bytes + scale_overhead + other_params) / 1e6
```

---

## Dashboard

Three panels at `http://localhost:8501`:

| Panel | What it shows |
|---|---|
| Pareto scatter (log scale) | Model Size (MB) on x-axis, Perplexity on y-axis. Bubble size = bit-width. Dotted line = Pareto frontier. |
| Bar charts | Size reduction % vs FP16; PPL degradation % vs FP16 (log scale so INT8 isn't invisible next to INT2's collapse). |
| Results table | All metrics, sortable. Best method per bit-width highlighted in green. |
| AWQ vs Uniform gap | Bar chart of PPL improvement from AWQ over Uniform at each bit-width. |

---

## Implementation Notes

- **No custom CUDA kernels** — weights are stored as dequantized float32, so the standard PyTorch forward pass is used. This measures the *information loss* from quantization, not inference throughput.
- **GPT-2 uses `Conv1D`** (from `transformers.pytorch_utils`), not `nn.Linear`. Its weight is stored transposed (`[in, out]`). The `get_weight_2d` / `set_weight_2d` helpers in [src/quantization/base.py](src/quantization/base.py) normalise this transparently.
- **MPS support** — device auto-detected; runs on Apple Silicon GPU out of the box.

---

## Requirements

- Python 3.11+
- PyTorch 2.1+
- See [requirements.txt](requirements.txt) for the full list
