"""
Benchmark runner for BitSmith Phase 1.

Evaluates Standard PTQ (uniform) and AWQ at INT2 / INT4 / INT8 on GPT-2 Small,
measuring:
  - Model size in MB (estimated compressed size)
  - Perplexity on WikiText-2 validation set

Results are written to `results/benchmark_results.json`.
"""

from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from datasets import load_dataset
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from .quantization.awq import apply_awq
from .quantization.base import compute_model_size_mb
from .quantization.uniform import apply_uniform_ptq


# ─────────────────────────────────────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────────────────────────────────────

MODEL_ID = "gpt2"
SEQ_LEN = 512
N_CALIB = 100       # calibration samples for AWQ
N_EVAL = 256        # evaluation samples for perplexity
GROUP_SIZE = 128


# ─────────────────────────────────────────────────────────────────────────────
# Data utilities
# ─────────────────────────────────────────────────────────────────────────────

def _load_wikitext2(tokenizer, seq_len: int, split: str, n_samples: int) -> list[torch.Tensor]:
    """
    Load WikiText-2 and return a list of tokenized chunks of length `seq_len`.
    """
    dataset = load_dataset("wikitext", "wikitext-2-raw-v1", split=split)
    text = "\n\n".join(dataset["text"])
    tokens = tokenizer(text, return_tensors="pt").input_ids[0]  # [total_tokens]

    chunks = []
    for i in range(0, min(len(tokens), n_samples * seq_len), seq_len):
        chunk = tokens[i : i + seq_len]
        if len(chunk) == seq_len:
            chunks.append(chunk.unsqueeze(0))  # [1, seq_len]
        if len(chunks) >= n_samples:
            break
    return chunks


# ─────────────────────────────────────────────────────────────────────────────
# Perplexity evaluation
# ─────────────────────────────────────────────────────────────────────────────

def compute_perplexity(
    model: nn.Module,
    eval_chunks: list[torch.Tensor],
    device: torch.device,
    verbose: bool = False,
) -> float:
    """
    Compute perplexity = exp(mean cross-entropy) over eval_chunks.

    Each chunk is [1, seq_len]; we compute loss on tokens [1:] conditioned
    on tokens [:-1] (standard causal LM evaluation).
    """
    model.eval()
    total_nll = 0.0
    total_tokens = 0
    loss_fn = nn.CrossEntropyLoss(reduction="sum")

    iterator = tqdm(eval_chunks, desc="Evaluating perplexity", leave=False) if verbose else eval_chunks

    with torch.no_grad():
        for chunk in iterator:
            input_ids = chunk.to(device)           # [1, seq_len]
            labels = input_ids[:, 1:].contiguous()  # [1, seq_len-1]

            logits = model(input_ids).logits        # [1, seq_len, vocab]
            logits = logits[:, :-1, :].contiguous() # [1, seq_len-1, vocab]

            nll = loss_fn(logits.view(-1, logits.size(-1)), labels.view(-1))
            total_nll += nll.item()
            total_tokens += labels.numel()

    ppl = math.exp(total_nll / total_tokens)
    return round(ppl, 4)


# ─────────────────────────────────────────────────────────────────────────────
# Baseline size (FP16)
# ─────────────────────────────────────────────────────────────────────────────

def _fp16_size_mb(model: nn.Module) -> float:
    """Actual size of model parameters stored as FP16."""
    total_bytes = sum(p.numel() * 2 for p in model.parameters())
    return total_bytes / 1e6


# ─────────────────────────────────────────────────────────────────────────────
# Main benchmark orchestrator
# ─────────────────────────────────────────────────────────────────────────────

def run_benchmark(
    bits_list: list[int],
    methods: list[str],
    output_dir: str | Path = "results",
    device_str: str = "auto",
    verbose: bool = True,
) -> list[dict[str, Any]]:
    """
    Run all quantization experiments and return a list of result dicts.

    Args:
        bits_list:  List of bit-widths to evaluate, e.g. [8, 4, 2].
        methods:    Quantization methods: subset of ["uniform", "awq"].
        output_dir: Directory to write benchmark_results.json.
        device_str: "auto", "cpu", "cuda", or "mps".
        verbose:    Print progress.

    Returns:
        List of result dicts, one per (method, bits) combination.
    """
    # ── Device selection ──────────────────────────────────────────────────────
    if device_str == "auto":
        if torch.cuda.is_available():
            device = torch.device("cuda")
        elif torch.backends.mps.is_available():
            device = torch.device("mps")
        else:
            device = torch.device("cpu")
    else:
        device = torch.device(device_str)

    if verbose:
        print(f"\n{'='*60}")
        print(f"  BitSmith Quantization Benchmark")
        print(f"  Model : {MODEL_ID}")
        print(f"  Device: {device}")
        print(f"  Methods: {methods}  |  Bits: {bits_list}")
        print(f"{'='*60}\n")

    # ── Load model and tokenizer ──────────────────────────────────────────────
    if verbose:
        print("Loading model and tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    base_model = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=torch.float32)
    base_model = base_model.to(device)
    base_model.eval()

    # ── Load data ─────────────────────────────────────────────────────────────
    if verbose:
        print("Loading WikiText-2...")
    calib_chunks = _load_wikitext2(tokenizer, SEQ_LEN, split="train", n_samples=N_CALIB)
    eval_chunks  = _load_wikitext2(tokenizer, SEQ_LEN, split="validation", n_samples=N_EVAL)

    if verbose:
        print(f"  Calibration chunks : {len(calib_chunks)}")
        print(f"  Evaluation chunks  : {len(eval_chunks)}\n")

    results: list[dict[str, Any]] = []

    # ── FP16 baseline ─────────────────────────────────────────────────────────
    if verbose:
        print("Running FP16 baseline...")
    t0 = time.time()
    baseline_ppl = compute_perplexity(base_model, eval_chunks, device, verbose=verbose)
    baseline_size = _fp16_size_mb(base_model)
    elapsed = time.time() - t0

    baseline_entry: dict[str, Any] = {
        "method": "FP16 (baseline)",
        "bits": 16,
        "perplexity": baseline_ppl,
        "size_mb": round(baseline_size, 2),
        "size_reduction_pct": 0.0,
        "ppl_degradation_pct": 0.0,
        "elapsed_s": round(elapsed, 1),
    }
    results.append(baseline_entry)
    if verbose:
        _print_result(baseline_entry)

    # ── Quantized models ──────────────────────────────────────────────────────
    for bits in bits_list:
        for method in methods:
            if verbose:
                print(f"\nRunning {method.upper()} INT{bits}...")

            t0 = time.time()

            if method == "uniform":
                q_model, size_mb = apply_uniform_ptq(
                    base_model, bits=bits, group_size=GROUP_SIZE, verbose=verbose
                )
            elif method == "awq":
                calib_inputs = [c.to(device) for c in calib_chunks]
                q_model, size_mb = apply_awq(
                    base_model,
                    calibration_inputs=calib_inputs,
                    bits=bits,
                    group_size=GROUP_SIZE,
                    verbose=verbose,
                )
            else:
                raise ValueError(f"Unknown method: {method!r}")

            ppl = compute_perplexity(q_model, eval_chunks, device, verbose=verbose)
            elapsed = time.time() - t0

            size_reduction = (1 - size_mb / baseline_size) * 100
            ppl_degradation = (ppl / baseline_ppl - 1) * 100

            entry: dict[str, Any] = {
                "method": f"{method.upper()} INT{bits}",
                "bits": bits,
                "perplexity": ppl,
                "size_mb": round(size_mb, 2),
                "size_reduction_pct": round(size_reduction, 1),
                "ppl_degradation_pct": round(ppl_degradation, 1),
                "elapsed_s": round(elapsed, 1),
                "_method_key": method,
            }
            results.append(entry)

            if verbose:
                _print_result(entry)

            # Free memory
            del q_model
            if device.type == "cuda":
                torch.cuda.empty_cache()

    # ── Save results ──────────────────────────────────────────────────────────
    output_path = Path(output_dir) / "benchmark_results.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2)

    if verbose:
        print(f"\n{'='*60}")
        print(f"  Results saved to: {output_path}")
        print(f"{'='*60}\n")

    return results


# ─────────────────────────────────────────────────────────────────────────────
# Pretty-print helper
# ─────────────────────────────────────────────────────────────────────────────

def _print_result(r: dict[str, Any]) -> None:
    ppl_str = f"{r['perplexity']:.2f}"
    size_str = f"{r['size_mb']:.1f} MB"
    red_str = f"-{r['size_reduction_pct']:.1f}%" if r["size_reduction_pct"] > 0 else "  (baseline)"
    deg_str = f"+{r['ppl_degradation_pct']:.1f}%" if r["ppl_degradation_pct"] > 0 else "  (baseline)"
    print(
        f"  {r['method']:20s} | PPL: {ppl_str:>8}  ({deg_str:>10})  "
        f"| Size: {size_str:>9}  ({red_str:>10})  "
        f"| {r['elapsed_s']:.0f}s"
    )
