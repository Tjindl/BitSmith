#!/usr/bin/env python3
"""
BitSmith Phase 2 — Weight Exporter
------------------------------------
Loads GPT-2 small, runs AWQ calibration, packs weights to INT4,
and writes a binary .weights file loadable by the C++ inference engine.

Usage:
  python python/export_weights.py [--output model.weights] [--bits 4] \\
                                  [--group-size 128] [--n-calib 32]
"""

import argparse
import os
import struct
import sys

import numpy as np
import torch

# Project root on the path so we can import src/
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.quantization.base import get_weight_2d, quantize_to_packed
from src.quantization.awq import apply_awq

# ─────────────────────────────────────────────────────────────────────────────
# Binary format constants (mirror of weights_io.hpp)
# ─────────────────────────────────────────────────────────────────────────────

DTYPE_F32  = 0
DTYPE_INT4 = 1

BTSM_MAGIC   = b"BTSM"   # 4 bytes — matches uint32 0x4D535442 (little-endian)
BTSM_VERSION = 1

# ─────────────────────────────────────────────────────────────────────────────
# Binary writer helpers
# ─────────────────────────────────────────────────────────────────────────────

def _write_header(
    f,
    n_layers: int,
    n_heads: int,
    d_model: int,
    vocab_size: int,
    max_seq_len: int,
    bits: int,
    group_size: int,
) -> None:
    """Write the 52-byte BTSM header (little-endian)."""
    arch = b"gpt2" + b"\x00" * 12          # null-padded to 16 bytes
    # Format: 4s I 16s I I I I I I I  → 4+4+16+28 = 52 bytes
    f.write(
        struct.pack(
            "<4sI16sIIIIIII",
            BTSM_MAGIC,
            BTSM_VERSION,
            arch,
            n_layers,
            n_heads,
            d_model,
            vocab_size,
            max_seq_len,
            bits,
            group_size,
        )
    )


def _write_tensor(f, name: str, dtype: int, shape: list, data: bytes) -> None:
    """Write one tensor record."""
    name_b = name.encode("utf-8")
    f.write(struct.pack("<I", len(name_b)))     # name_len
    f.write(name_b)                              # name (no null terminator)
    f.write(struct.pack("<B", dtype))            # dtype
    f.write(struct.pack("<I", len(shape)))       # ndim
    for d in shape:
        f.write(struct.pack("<I", d))            # shape dimensions
    f.write(struct.pack("<Q", len(data)))        # nbytes
    f.write(data)                                # raw bytes


def _write_f32(f, name: str, arr) -> None:
    """Write a float32 ndarray as a DTYPE_F32 tensor."""
    arr = np.asarray(arr, dtype=np.float32)
    _write_tensor(f, name, DTYPE_F32, list(arr.shape), arr.tobytes())


def _write_int4(
    f,
    name: str,
    packed_bytes: bytes,
    out_features: int,
    in_features: int,
) -> None:
    """Write packed INT4 weight with shape [out_features, in_features//2]."""
    shape = [out_features, in_features // 2]
    _write_tensor(f, name, DTYPE_INT4, shape, packed_bytes)


# ─────────────────────────────────────────────────────────────────────────────
# Calibration data loader
# ─────────────────────────────────────────────────────────────────────────────

def _load_calibration(tokenizer, n_calib: int, seq_len: int, device: str) -> list:
    from datasets import load_dataset

    dataset = load_dataset("wikitext", "wikitext-2-raw-v1", split="train")
    text = "\n".join(dataset["text"])
    enc = tokenizer(text, return_tensors="pt", truncation=False)
    all_ids = enc["input_ids"].squeeze(0)

    calib = []
    step = max(1, len(all_ids) // n_calib)
    for i in range(n_calib):
        start = i * step
        chunk = all_ids[start : start + seq_len]
        if len(chunk) < seq_len:
            break
        calib.append(chunk.unsqueeze(0).to(device))
    return calib


# ─────────────────────────────────────────────────────────────────────────────
# Main export function
# ─────────────────────────────────────────────────────────────────────────────

def export(
    output_path: str,
    bits: int = 4,
    group_size: int = 128,
    n_calib: int = 32,
    device: str = "cpu",
) -> None:
    from transformers import GPT2LMHeadModel, GPT2Tokenizer

    assert bits == 4, "C++ engine currently only supports bits=4 (nibble packing)"

    print("Loading GPT-2 small ...")
    tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
    model = GPT2LMHeadModel.from_pretrained("gpt2", torch_dtype=torch.float32)
    model = model.to(device).eval()

    cfg = model.config
    n_layers    = cfg.n_layer
    n_heads     = cfg.n_head
    d_model     = cfg.n_embd
    vocab_size  = cfg.vocab_size
    max_seq_len = cfg.n_positions

    print(
        f"  arch: GPT-2 small  "
        f"layers={n_layers}  heads={n_heads}  d_model={d_model}  "
        f"vocab={vocab_size}  max_seq={max_seq_len}"
    )
    print(f"  quantization: INT{bits}, group_size={group_size}")

    print(f"\nLoading calibration data ({n_calib} sequences × 512 tokens) ...")
    calib = _load_calibration(tokenizer, n_calib, seq_len=512, device=device)
    print(f"  {len(calib)} sequences ready.")

    print("\nRunning AWQ calibration + quantization ...")
    awq_model, est_mb = apply_awq(
        model, calib, bits=bits, group_size=group_size, verbose=True
    )
    print(f"  AWQ done.  Estimated compressed size: {est_mb:.1f} MB")

    print(f"\nWriting {output_path} ...")
    with open(output_path, "wb") as f:

        # ── Header ────────────────────────────────────────────────────────────
        _write_header(
            f, n_layers, n_heads, d_model, vocab_size, max_seq_len, bits, group_size
        )

        # ── Embeddings (float32) ──────────────────────────────────────────────
        _write_f32(f, "wte", awq_model.transformer.wte.weight.detach().cpu().float().numpy())
        _write_f32(f, "wpe", awq_model.transformer.wpe.weight.detach().cpu().float().numpy())

        # ── Transformer blocks ────────────────────────────────────────────────
        for i, block in enumerate(awq_model.transformer.h):
            p = f"h.{i}"

            # Layer norms (float32)
            _write_f32(f, f"{p}.ln_1.weight", block.ln_1.weight.detach().cpu().float().numpy())
            _write_f32(f, f"{p}.ln_1.bias",   block.ln_1.bias.detach().cpu().float().numpy())
            _write_f32(f, f"{p}.ln_2.weight", block.ln_2.weight.detach().cpu().float().numpy())
            _write_f32(f, f"{p}.ln_2.bias",   block.ln_2.bias.detach().cpu().float().numpy())

            # Quantized linear layers
            linear_layers = [
                (f"{p}.attn.c_attn", block.attn.c_attn),
                (f"{p}.attn.c_proj", block.attn.c_proj),
                (f"{p}.mlp.c_fc",    block.mlp.c_fc),
                (f"{p}.mlp.c_proj",  block.mlp.c_proj),
            ]

            for layer_name, module in linear_layers:
                # get_weight_2d always returns [out_features, in_features]
                W = get_weight_2d(module).detach().float()
                out_f, in_f = W.shape

                packed_bytes, scales, zeros = quantize_to_packed(
                    W, bits=bits, group_size=group_size
                )

                _write_int4(f, f"{layer_name}.weight", packed_bytes, out_f, in_f)
                _write_f32(f, f"{layer_name}.scales", scales.detach().cpu().float().numpy())
                _write_f32(f, f"{layer_name}.zeros",  zeros.detach().cpu().float().numpy())

                # Bias (float32, optional)
                if module.bias is not None:
                    _write_f32(
                        f, f"{layer_name}.bias", module.bias.detach().cpu().float().numpy()
                    )

        # ── Final layer norm (float32) ────────────────────────────────────────
        _write_f32(f, "ln_f.weight", awq_model.transformer.ln_f.weight.detach().cpu().float().numpy())
        _write_f32(f, "ln_f.bias",   awq_model.transformer.ln_f.bias.detach().cpu().float().numpy())

    actual_mb = os.path.getsize(output_path) / 1e6
    print(f"  Done — {output_path}  ({actual_mb:.1f} MB on disk)")


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Export GPT-2 INT4 weights for the BitSmith C++ engine"
    )
    parser.add_argument("--output",     default="model.weights",
                        help="Output .weights file path (default: model.weights)")
    parser.add_argument("--bits",       type=int, default=4,
                        help="Quantization bit-width (only 4 is supported, default: 4)")
    parser.add_argument("--group-size", type=int, default=128,
                        help="Per-group quantization group size (default: 128)")
    parser.add_argument("--n-calib",    type=int, default=32,
                        help="Number of calibration sequences (default: 32)")
    parser.add_argument("--device",     default="cpu",
                        help="Torch device for calibration: cpu | mps | cuda (default: cpu)")
    args = parser.parse_args()

    export(
        output_path=args.output,
        bits=args.bits,
        group_size=args.group_size,
        n_calib=args.n_calib,
        device=args.device,
    )
