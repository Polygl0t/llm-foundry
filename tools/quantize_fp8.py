#!/usr/bin/env python3
"""Quantize a Hugging Face model to Fine-grained FP8 (E4M3, block-wise scales).

Weights are quantized on the GPU while loading, then saved as a regular
Hugging Face checkpoint that carries its own `quantization_config`.
The tokenizer files are copied verbatim, and `lm_head` plus linear layers whose shape is not a
multiple of the block size (e.g. 32- or 1-wide MoE/linear-attention gates) stay in bf16.
Needs one GPU.

Installation of requirements (modify as needed):
    python -m venv .venv_quants && source .venv_quants/bin/activate
    pip install torch==2.13.0+cu130 --index-url https://download.pytorch.org/whl/cu130
    pip install numpy==2.3.2 transformers==5.24.1 accelerate==1.13.0 kernels==0.18.2 safetensors

    # transformers 5.24.1 needs kernels>=0.18.2,<0.19 and loads the FP8 kernel from the Hub.
    export HF_HOME=/path/to/cache
    python -c 'from kernels import get_kernel; get_kernel("kernels-community/finegrained-fp8", version=4)'
    export HF_HUB_OFFLINE=1    # on nodes without internet

Usage:
    # writes an FP8 checkpoint; load it later with AutoModelForCausalLM.from_pretrained(OUTPUT_DIR)
    python quantize_fp8.py MODEL_DIR OUTPUT_DIR [--block-size 128] [--device-map cuda]

Notes:
    - generation_config.json is saved as it is when quantizing.
    - Loading the FP8 checkpoint in transformers uses the same Hub kernel (or a Triton fallback).
"""

import argparse
import gc
import json
import logging
import re
import shutil
import sys
from pathlib import Path

import torch
from transformers import AutoConfig, AutoModelForCausalLM, FineGrainedFP8Config

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("quantize_fp8")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("model_dir", type=Path, help="Folder holding the source (bf16/fp16) HF model.")
    p.add_argument("output_dir", type=Path, help="Where to write the FP8 checkpoint.")
    p.add_argument(
        "--block-size",
        type=int,
        default=128,
        help="Square weight block sharing one scale. 0 = one scale per weight tensor. (default: 128)",
    )
    p.add_argument(
        "--modules-to-not-convert",
        nargs="*",
        default=["lm_head"],
        help="Module names kept in high precision. (default: lm_head)",
    )
    p.add_argument(
        "--dtype",
        default="bfloat16",
        choices=["bfloat16", "float16", "float32"],
        help="Dtype of the non-quantized tensors. (default: bfloat16)",
    )
    p.add_argument(
        "--device-map",
        default="cuda",
        help='"cuda" = one GPU (default), "auto" = spread over all visible GPUs.',
    )
    p.add_argument("--max-shard-size", default="5GB", help="Safetensors shard size. (default: 5GB)")
    p.add_argument(
        "--overwrite", action="store_true", help="Replace OUTPUT_DIR if it already holds a model."
    )
    return p.parse_args()


TOKENIZER_FILES = (
    "tokenizer.json",
    "tokenizer.model",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "added_tokens.json",
    "vocab.json",
    "merges.txt",
    "chat_template*",
)


def copy_tokenizer_files(src: Path, dst: Path) -> None:
    for pattern in TOKENIZER_FILES:
        for f in src.glob(pattern):
            shutil.copy2(f, dst / f.name)


def unaligned_linears(model_dir: Path, block: int) -> list:
    """Linear layers whose shape is not a multiple of the FP8 block (e.g. 32- or 1-wide gates).

    Transformers would still convert them and then report a bogus missing `weight_scale_inv`;
    they are tiny, so they stay in bf16 instead. Entries are `parent.child` (no layer index).
    """
    config = AutoConfig.from_pretrained(model_dir)
    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(config)
    names = set()
    for name, module in model.named_modules():
        if isinstance(module, torch.nn.Linear) and any(d % block for d in module.weight.shape):
            names.add(".".join(re.sub(r"\.\d+\.", ".", name).split(".")[-2:]))
    return sorted(names)


def dir_size_gib(path: Path) -> float:
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file()) / 2**30


def main() -> int:
    args = parse_args()

    if not args.model_dir.is_dir():
        log.error("Model folder not found: %s", args.model_dir)
        return 1
    if not torch.cuda.is_available():
        log.error("CUDA is required to quantize while loading.")
        return 1
    if (args.output_dir / "config.json").exists() and not args.overwrite:
        log.error("%s already holds a model (use --overwrite).", args.output_dir)
        return 1

    args.output_dir.mkdir(parents=True, exist_ok=True)
    block = (args.block_size, args.block_size) if args.block_size > 0 else None
    skip = list(args.modules_to_not_convert)
    if block:
        unaligned = unaligned_linears(args.model_dir, args.block_size)
        log.info(
            "Kept in high precision (shape not a multiple of %d): %s", args.block_size, unaligned
        )
        skip += unaligned
    quant_config = FineGrainedFP8Config(
        weight_block_size=block,
        activation_scheme="dynamic",
        modules_to_not_convert=skip or None,
    )

    log.info(
        "Loading %s (dtype=%s, device_map=%s, block=%s)",
        args.model_dir,
        args.dtype,
        args.device_map,
        block,
    )
    model = AutoModelForCausalLM.from_pretrained(
        args.model_dir,
        quantization_config=quant_config,
        dtype=getattr(torch, args.dtype),
        device_map=args.device_map,
    )
    n_fp8 = sum(p.numel() for p in model.parameters() if p.dtype == torch.float8_e4m3fn)
    n_all = sum(p.numel() for p in model.parameters())
    log.info("FP8 parameters: %.2fB of %.2fB", n_fp8 / 1e9, n_all / 1e9)
    if n_fp8 == 0:
        log.error("No tensor was quantized to float8_e4m3fn; refusing to save.")
        return 1

    log.info("Saving to %s", args.output_dir)
    model.save_pretrained(
        args.output_dir, max_shard_size=args.max_shard_size, safe_serialization=True
    )
    del model
    gc.collect()
    torch.cuda.empty_cache()

    copy_tokenizer_files(args.model_dir, args.output_dir)

    saved = json.loads((args.output_dir / "config.json").read_text())
    if "quantization_config" not in saved:
        log.error("Saved config.json has no quantization_config.")
        return 1
    log.info("quantization_config: %s", saved["quantization_config"])
    log.info("Done: %.1f GiB written to %s", dir_size_gib(args.output_dir), args.output_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
