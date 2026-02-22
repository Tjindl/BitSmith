#!/usr/bin/env python3
"""
BitSmith Phase 1 — CLI entry point for quantization benchmarking.

Usage examples:
    # Full benchmark (all methods, all bit-widths)
    python scripts/run_benchmark.py

    # Fast smoke-test (INT8 only, uniform only)
    python scripts/run_benchmark.py --bits 8 --methods uniform

    # INT4 and INT8, both methods, explicit output directory
    python scripts/run_benchmark.py --bits 4 8 --methods uniform awq --output results/

    # Force CPU
    python scripts/run_benchmark.py --device cpu
"""

import argparse
import sys
from pathlib import Path

# Allow running from the repo root without installing the package
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.benchmark import run_benchmark


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="BitSmith — Post-Training Quantization Benchmark",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--bits",
        nargs="+",
        type=int,
        default=[8, 4, 2],
        metavar="N",
        help="Bit-widths to benchmark (default: 8 4 2)",
    )
    parser.add_argument(
        "--methods",
        nargs="+",
        choices=["uniform", "awq"],
        default=["uniform", "awq"],
        help="Quantization methods to run (default: uniform awq)",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="results",
        metavar="DIR",
        help="Output directory for benchmark_results.json (default: results/)",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=["auto", "cpu", "cuda", "mps"],
        help="Device to use (default: auto-detect)",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress progress bars and per-result printing",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    results = run_benchmark(
        bits_list=sorted(args.bits, reverse=True),  # high → low bits
        methods=args.methods,
        output_dir=args.output,
        device_str=args.device,
        verbose=not args.quiet,
    )

    print(f"\nDone. {len(results)} configurations benchmarked.")
    print(f"Results saved to: {Path(args.output) / 'benchmark_results.json'}")
    print("\nTo view the dashboard, run:")
    print("  streamlit run dashboard/app.py\n")


if __name__ == "__main__":
    main()
