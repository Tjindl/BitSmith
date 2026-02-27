#!/usr/bin/env python3
"""
BitSmith Phase 3 — Structured Pruning Benchmark

Sweeps over pruning ratios (head and neuron) and optionally applies AWQ INT4
quantization after pruning.  Results are saved to results/pruning_results.json
in a schema compatible with benchmark_results.json.

Usage
-----
  python scripts/run_pruning_benchmark.py [options]

Options
-------
  --head-ratios    0.3 0.5 0.7   fractions of heads to prune  (default: 0.3 0.5 0.7)
  --neuron-ratios  0.3 0.5 0.7   fractions of neurons to prune (default: 0.3 0.5 0.7)
  --quantize                      also apply AWQ INT4 after pruning
  --n-calib        N              calibration sequences (default: 100)
  --n-eval         N              evaluation sequences for perplexity (default: 256)
  --output         DIR            output directory (default: results/)
  --device         {auto,cpu,mps,cuda}
  --quiet                         suppress progress bars
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

# Ensure the project root is on the path
sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.benchmark import _load_wikitext2, compute_perplexity, _fp16_size_mb
from src.pruning.structured import apply_structured_pruning
from src.quantization.awq import apply_awq
from src.quantization.base import compute_model_size_mb


# ─────────────────────────────────────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────────────────────────────────────

MODEL_ID   = "gpt2"
SEQ_LEN    = 512
GROUP_SIZE = 128


# ─────────────────────────────────────────────────────────────────────────────
# Argument parsing
# ─────────────────────────────────────────────────────────────────────────────

def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="BitSmith Phase 3 — Structured Pruning Benchmark",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--head-ratios", nargs="+", type=float, default=[0.3, 0.5, 0.7],
        metavar="R",
        help="Head pruning ratios to sweep (fraction of heads removed globally)",
    )
    parser.add_argument(
        "--neuron-ratios", nargs="+", type=float, default=[0.3, 0.5, 0.7],
        metavar="R",
        help="Neuron pruning ratios to sweep (fraction of MLP neurons removed globally)",
    )
    parser.add_argument(
        "--quantize", action="store_true",
        help="Apply AWQ INT4 quantization after pruning",
    )
    parser.add_argument(
        "--n-calib", type=int, default=100, metavar="N",
        help="Number of calibration sequences for importance scoring (and AWQ)",
    )
    parser.add_argument(
        "--n-eval", type=int, default=256, metavar="N",
        help="Number of sequences for perplexity evaluation",
    )
    parser.add_argument(
        "--output", default="results", metavar="DIR",
        help="Directory to write pruning_results.json",
    )
    parser.add_argument(
        "--device", default="auto", choices=["auto", "cpu", "mps", "cuda"],
        help="Compute device",
    )
    parser.add_argument(
        "--quiet", action="store_true",
        help="Suppress progress bars",
    )
    parser.add_argument(
        "--append", action="store_true",
        help="Append to existing pruning_results.json instead of overwriting",
    )
    return parser.parse_args()


# ─────────────────────────────────────────────────────────────────────────────
# Device selection
# ─────────────────────────────────────────────────────────────────────────────

def _select_device(device: str) -> torch.device:
    if device == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(device)


# ─────────────────────────────────────────────────────────────────────────────
# Main benchmark
# ─────────────────────────────────────────────────────────────────────────────

def run_pruning_benchmark(
    head_ratios:   list[float],
    neuron_ratios: list[float],
    quantize:      bool,
    n_calib:       int,
    n_eval:        int,
    output_dir:    str,
    device_str:    str,
    verbose:       bool,
    append:        bool = False,
) -> None:
    device = _select_device(device_str)
    print(f"\n[prune] Device : {device}")
    print(f"[prune] Model  : {MODEL_ID}")
    print(f"[prune] Calib  : {n_calib} sequences × {SEQ_LEN} tokens")
    print(f"[prune] Eval   : {n_eval} sequences × {SEQ_LEN} tokens")
    print(f"[prune] Quantize after pruning: {quantize}")

    # ── Load model & tokenizer ────────────────────────────────────────────────
    print("\nLoading model ...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=torch.float32)
    model = model.to(device).eval()

    baseline_size = _fp16_size_mb(model)
    print(f"  FP16 baseline size: {baseline_size:.1f} MB")

    # ── Calibration data (shared across all runs) ─────────────────────────────
    print("Loading calibration data ...")
    calib_chunks = _load_wikitext2(tokenizer, SEQ_LEN, "train", n_calib)
    calib_data   = [c.to(device) for c in calib_chunks]
    print(f"  {len(calib_data)} calibration sequences ready.")

    # ── Evaluation data ───────────────────────────────────────────────────────
    print("Loading evaluation data ...")
    eval_chunks = _load_wikitext2(tokenizer, SEQ_LEN, "validation", n_eval)
    eval_data   = [c.to(device) for c in eval_chunks]
    print(f"  {len(eval_data)} evaluation sequences ready.")

    # ── FP16 baseline perplexity ──────────────────────────────────────────────
    print("\nComputing FP16 baseline perplexity ...")
    t0 = time.time()
    baseline_ppl = compute_perplexity(model, eval_data, device, verbose=verbose)
    baseline_elapsed = time.time() - t0
    print(f"  Baseline perplexity: {baseline_ppl:.4f}  ({baseline_elapsed:.1f}s)")

    results: list[dict] = []

    # ── Sweep ─────────────────────────────────────────────────────────────────
    total_runs = len(head_ratios) * len(neuron_ratios)
    run_idx = 0
    for head_ratio in head_ratios:
        for neuron_ratio in neuron_ratios:
            run_idx += 1
            label = f"PRUNE {head_ratio:.0%}H/{neuron_ratio:.0%}N"
            if quantize:
                label += " + INT4"
            print(f"\n[{run_idx}/{total_runs}] {label}")

            t_start = time.time()

            # ── Prune ────────────────────────────────────────────────────────
            pruned_model, stats = apply_structured_pruning(
                model, calib_data,
                head_ratio=head_ratio,
                neuron_ratio=neuron_ratio,
                verbose=verbose,
            )
            n_heads_pruned   = stats["n_heads_pruned"]
            n_neurons_pruned = stats["n_neurons_pruned"]
            print(
                f"  Pruned {n_heads_pruned} heads, {n_neurons_pruned} neurons"
            )

            # ── Optional: INT4 AWQ quantization ──────────────────────────────
            if quantize:
                print("  Applying AWQ INT4 ...")
                pruned_model, est_mb = apply_awq(
                    pruned_model, calib_data,
                    bits=4, group_size=GROUP_SIZE, verbose=verbose,
                )
                size_mb = est_mb
                bits    = 4
            else:
                # Estimate size at FP16 for the pruned (but not quantized) model
                size_mb = compute_model_size_mb(pruned_model, linear_bits=16)
                bits    = 16

            # ── Evaluate ─────────────────────────────────────────────────────
            print("  Evaluating perplexity ...")
            ppl = compute_perplexity(pruned_model, eval_data, device, verbose=verbose)

            elapsed = time.time() - t_start

            size_reduction_pct   = (baseline_size - size_mb) / baseline_size * 100
            ppl_degradation_pct  = (ppl / baseline_ppl - 1.0) * 100

            print(
                f"  PPL: {ppl:.4f} ({ppl_degradation_pct:+.1f}% vs baseline)  "
                f"Size: {size_mb:.1f} MB ({size_reduction_pct:.1f}% reduction)  "
                f"Elapsed: {elapsed:.1f}s"
            )

            entry: dict = {
                "method":              label,
                "bits":                bits,
                "head_ratio":          head_ratio,
                "neuron_ratio":        neuron_ratio,
                "perplexity":          ppl,
                "size_mb":             round(size_mb, 2),
                "size_reduction_pct":  round(size_reduction_pct, 2),
                "ppl_degradation_pct": round(ppl_degradation_pct, 4),
                "elapsed_s":           round(elapsed, 1),
                "n_heads_pruned":      n_heads_pruned,
                "n_neurons_pruned":    n_neurons_pruned,
            }
            results.append(entry)

            # Free pruned model memory before next run
            del pruned_model
            if device.type == "cuda":
                torch.cuda.empty_cache()

    # ── Save results ──────────────────────────────────────────────────────────
    out_dir  = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "pruning_results.json"

    if append and out_path.exists():
        with open(out_path) as f:
            existing = json.load(f)
        results = existing + results

    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)

    print(f"\n[prune] Results saved to {out_path}")
    print("[prune] Open the dashboard to view Phase 3 results:  make dashboard")


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    args = _parse_args()
    run_pruning_benchmark(
        head_ratios   = args.head_ratios,
        neuron_ratios = args.neuron_ratios,
        quantize      = args.quantize,
        n_calib       = args.n_calib,
        n_eval        = args.n_eval,
        output_dir    = args.output,
        device_str    = args.device,
        verbose       = not args.quiet,
        append        = args.append,
    )


if __name__ == "__main__":
    main()
