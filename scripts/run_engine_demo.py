#!/usr/bin/env python3
"""
BitSmith Phase 2 — End-to-End C++ Engine Demo
-----------------------------------------------
1. Exports GPT-2 INT4 weights to a .weights file (if not already present).
2. Loads the weights into the C++ BitSmithEngine via pybind11.
3. Runs greedy text generation from a prompt and reports throughput.

Usage:
  python scripts/run_engine_demo.py
  python scripts/run_engine_demo.py --prompt "Once upon a time" --max-new-tokens 80
  python scripts/run_engine_demo.py --weights /tmp/gpt2.weights --export
"""

import argparse
import os
import subprocess
import sys
import time

# Add python/ to path so bitsmith_engine is importable
_repo_root = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, os.path.join(_repo_root, "python"))


def _export_weights(weights_path: str, n_calib: int = 32) -> None:
    """Invoke export_weights.py as a subprocess."""
    script = os.path.join(_repo_root, "python", "export_weights.py")
    cmd = [
        sys.executable, script,
        "--output", weights_path,
        "--bits", "4",
        "--group-size", "128",
        "--n-calib", str(n_calib),
    ]
    print(f"[demo] Exporting weights → {weights_path}")
    result = subprocess.run(cmd)
    if result.returncode != 0:
        print("[demo] export_weights.py failed — aborting.", file=sys.stderr)
        sys.exit(1)
    print()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="BitSmith INT4 C++ engine — generation demo"
    )
    parser.add_argument(
        "--weights", default="model.weights",
        help="Path to .weights file (default: model.weights)",
    )
    parser.add_argument(
        "--prompt", default="The meaning of life is",
        help="Text prompt for generation",
    )
    parser.add_argument(
        "--max-new-tokens", type=int, default=50,
        help="Maximum tokens to generate (default: 50)",
    )
    parser.add_argument(
        "--export", action="store_true",
        help="Force re-export of weights even if the file already exists",
    )
    parser.add_argument(
        "--n-calib", type=int, default=32,
        help="Calibration sequences for AWQ (only used when exporting, default: 32)",
    )
    args = parser.parse_args()

    # ── 1. Export weights if needed ───────────────────────────────────────────
    if args.export or not os.path.exists(args.weights):
        _export_weights(args.weights, n_calib=args.n_calib)
    else:
        print(f"[demo] Using existing weights file: {args.weights}")

    # ── 2. Load C++ engine ────────────────────────────────────────────────────
    from bitsmith_engine import BitSmithEngine

    print(f"[demo] Loading engine from {args.weights} ...")
    t_load_start = time.perf_counter()
    engine = BitSmithEngine(args.weights)
    t_load_end = time.perf_counter()

    print(f"[demo] {engine!r}")
    print(f"[demo] Device       : {engine.device_info()}")
    print(
        f"[demo] Architecture : {engine.n_layers} layers  "
        f"{engine.n_heads} heads  d_model={engine.d_model}"
    )
    print(f"[demo] Quantization : INT{engine.bits}  group_size={engine.group_size}")
    print(f"[demo] Load time    : {t_load_end - t_load_start:.2f}s")
    print()

    # ── 3. Smoke-test: single token forward pass ──────────────────────────────
    from transformers import GPT2Tokenizer

    tokenizer = GPT2Tokenizer.from_pretrained("gpt2")

    test_ids = [15496]  # "Hello"
    logits = engine.forward(test_ids)
    assert len(logits) == engine.vocab_size, (
        f"Expected {engine.vocab_size} logits, got {len(logits)}"
    )
    next_tok = max(range(len(logits)), key=lambda i: logits[i])
    print(
        f"[demo] Smoke test — forward([15496]):  "
        f"next_token={next_tok!r} ({tokenizer.decode([next_tok])!r})  "
        f"vocab_size={len(logits)} ✓"
    )
    print()

    # ── 4. Greedy generation ──────────────────────────────────────────────────
    prompt_ids = tokenizer.encode(args.prompt)
    print(f"[demo] Prompt: {args.prompt!r}  ({len(prompt_ids)} tokens)")

    t0 = time.perf_counter()
    generated = engine.generate(
        args.prompt,
        max_new_tokens=args.max_new_tokens,
        tokenizer=tokenizer,
    )
    t1 = time.perf_counter()
    elapsed = t1 - t0

    n_new = len(tokenizer.encode(generated)) - len(prompt_ids)
    toks_per_sec = n_new / elapsed if elapsed > 0 else 0

    print(f"\n{'─' * 60}")
    print(generated)
    print(f"{'─' * 60}")
    print(
        f"\n[demo] {n_new} new tokens in {elapsed:.2f}s  "
        f"({toks_per_sec:.1f} tok/s)  device={engine.device_info()}"
    )


if __name__ == "__main__":
    main()
