#!/usr/bin/env python3
"""Convert a Hugging Face model to GGUF (BF16) and quantize it with llama.cpp.

Pipeline: HF converter -> <name>-BF16.gguf -> llama-quantize -> Q8_0, Q4_K_M.
The BF16 file is both a requested output and the source of every quantized one. Afterwards the
GGUF tokenizer is compared against the Hugging Face tokenizer on a few probe strings.
Runs on CPU only.

The HF converter is llama.cpp's own convert_hf_to_gguf.py, except for SentencePiece-style BPE
tokenizers (Metaspace pre-tokenizer, e.g. Tucano), which llama.cpp cannot export. For those it
uses `convert_hf_to_gguf_spm.py`, which must then sit next to this script. Byte-level BPE
tokenizers (GPT/Qwen style) never need it.

Installation of requirements (modify as needed):
    python -m venv .venv_quants && source .venv_quants/bin/activate
    pip install torch==2.13.0+cu130 --index-url https://download.pytorch.org/whl/cu130
    pip install numpy==2.3.2 transformers==5.24.1 safetensors sentencepiece==0.2.1 "protobuf>=4.21"

    # llama.cpp: the converter and llama-quantize must come from the same commit. The tokenizer
    # patch in convert_hf_to_gguf_spm.py relies on its internals, so keep this commit.
    git clone https://github.com/ggml-org/llama.cpp.git
    git -C llama.cpp checkout --detach 5e4fda8ed04607671e9a993a7f029515620c0989
    pip install -e llama.cpp/gguf-py
    cmake -S llama.cpp -B llama.cpp/build -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=OFF \
        -DGGML_NATIVE=ON -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF
    cmake --build llama.cpp/build --target llama-quantize llama-tokenize -j "$(nproc)"
    export LLAMA_CPP_DIR=$PWD/llama.cpp    # or pass --llama-cpp-dir

Usage:
    # <out>/<name>-{BF16,Q8_0,Q4_K_M}.gguf
    python convert_gguf.py MODEL_DIR OUTPUT_DIR [--types BF16 Q8_0 Q4_K_M]

    # one folder per type next to the model: <MODEL_DIR>-BF16/, <MODEL_DIR>-Q8_0/, <MODEL_DIR>-Q4_K_M/
    python convert_gguf.py MODEL_DIR MODEL_DIR --per-type-dirs

Notes:
    - Sampling defaults (top_k, top_p, min_p, temperature, repetition_penalty) are copied from the
      model's generation_config.json into the GGUF metadata (general.sampling.*). Edit that file
      before converting; changing it afterwards does not update existing GGUF files.
    - If config.json declares MTP layers that the checkpoint lacks, --no-mtp is used automatically.
"""

import argparse
import json
import logging
import os
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("convert_gguf")

SUPPORTED_TYPES = ("BF16", "Q8_0", "Q4_K_M")
PROBES = [
    "O rato roeu a roupa do rei de Roma.",
    "Olá, mundo! Como você está hoje?",
    "def f(x):\n    return x**2 + 1\n",
    "  espaços   múltiplos\n\nlinhas\tTab\r\nCRLF",
    "Preço: R$ 1.234,56 em 2026-11-25; x=10;y=200;z=3000",
    "日本語と emoji 🙂 Ünïcödé àçêñtös ÇÃO",
    "<|im_start|>user\nOi<|im_end|>\n<|im_start|>assistant\n<think>\nPensando...\n</think>\n\nResposta.<|im_end|>\n",
]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("model_dir", type=Path, help="Folder holding the source HF model.")
    p.add_argument("output_dir", type=Path, help="Where to write the .gguf files.")
    p.add_argument(
        "--per-type-dirs",
        action="store_true",
        help="Treat OUTPUT_DIR as a prefix: each type is written to OUTPUT_DIR-<TYPE>/.",
    )
    p.add_argument("--name", default=None, help="File stem. (default: model folder name)")
    p.add_argument(
        "--types", nargs="+", default=list(SUPPORTED_TYPES), type=str.upper, choices=SUPPORTED_TYPES
    )
    p.add_argument(
        "--llama-cpp-dir",
        type=Path,
        default=os.environ.get("LLAMA_CPP_DIR"),
        help="llama.cpp checkout with build/bin/llama-quantize. (default: $LLAMA_CPP_DIR)",
    )
    p.add_argument(
        "--threads",
        type=int,
        default=int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count() or 1)),
        help="Threads for llama-quantize. (default: $SLURM_CPUS_PER_TASK or all cores)",
    )
    p.add_argument("--overwrite", action="store_true", help="Rebuild files that already exist.")
    p.add_argument(
        "--skip-tokenizer-check",
        action="store_true",
        help="Do not compare GGUF and HF tokenization.",
    )
    return p.parse_args()


def produce(target: Path, make_cmd: Callable[[Path], list], label: str, overwrite: bool) -> None:
    """Run the command writing to a temp file, so a killed job never leaves a partial .gguf."""
    if target.exists() and not overwrite:
        log.info("%s exists, skipping (use --overwrite): %s", label, target)
        return
    tmp = target.with_suffix(".tmp.gguf")
    tmp.unlink(missing_ok=True)
    cmd = [str(c) for c in make_cmd(tmp)]
    log.info("%s: %s", label, " ".join(cmd))
    start = time.time()
    subprocess.run(cmd, check=True)
    tmp.rename(target)
    log.info("%s finished in %.1f min", label, (time.time() - start) / 60)


def mtp_declared_but_absent(model_dir: Path) -> bool:
    """True when config.json declares MTP layers but the checkpoint holds no `mtp.*` tensors.

    Without --no-mtp the converter would still add the MTP block to block_count, producing a GGUF
    that promises layers it has no tensors for.
    """
    config = json.loads((model_dir / "config.json").read_text())
    n_mtp = {**config, **config.get("text_config", {})}.get("mtp_num_hidden_layers", 0)
    if not n_mtp:
        return False
    index = model_dir / "model.safetensors.index.json"
    if index.exists():
        names = json.loads(index.read_text())["weight_map"].keys()
    else:
        from safetensors import safe_open

        with safe_open(model_dir / "model.safetensors", "pt") as f:
            names = list(f.keys())
    return not any(n.startswith(("mtp.", "model.mtp.")) for n in names)


def is_spm_tokenizer(model_dir: Path) -> bool:
    """True for a BPE tokenizer.json that uses a Metaspace pre-tokenizer (needs the SPM exporter)."""
    path = model_dir / "tokenizer.json"
    if not path.is_file():
        return False
    pre = json.loads(path.read_text(encoding="utf-8")).get("pre_tokenizer") or {}
    return any(p.get("type") == "Metaspace" for p in pre.get("pretokenizers", [pre]))


def check_gguf(path: Path) -> None:
    from gguf import GGUFReader

    reader = GGUFReader(path)
    arch = bytes(reader.get_field("general.architecture").parts[-1]).decode()
    log.info(
        "%s: arch=%s tensors=%d size=%.1f GiB",
        path.name,
        arch,
        len(reader.tensors),
        path.stat().st_size / 2**30,
    )


def check_tokenizer(model_dir: Path, gguf_path: Path, llama_tokenize: Path) -> bool:
    """Compare llama.cpp token ids with the Hugging Face tokenizer on PROBES."""
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
    bad = 0
    for text in PROBES:
        ref = tok.encode(text, add_special_tokens=False).ids
        cmd = [
            str(llama_tokenize),
            "-m",
            str(gguf_path),
            "--ids",
            "--no-bos",
            "--log-disable",
            "-p",
            text,
        ]
        out = subprocess.run(cmd, capture_output=True, text=True, check=True).stdout.strip()
        got = json.loads(out)
        if got != ref:
            bad += 1
            log.error("Tokenizer mismatch on %r\n  hf:    %s\n  gguf:  %s", text, ref, got)
    log.info("Tokenizer check: %d/%d probes identical", len(PROBES) - bad, len(PROBES))
    return bad == 0


def main() -> int:
    args = parse_args()
    if args.llama_cpp_dir is None:
        log.error(
            "Set --llama-cpp-dir or $LLAMA_CPP_DIR (see the installation steps in the module docstring)."
        )
        return 1
    args.llama_cpp_dir = args.llama_cpp_dir.resolve()
    quantizer = args.llama_cpp_dir / "build" / "bin" / "llama-quantize"
    llama_tokenize = args.llama_cpp_dir / "build" / "bin" / "llama-tokenize"

    if not (args.model_dir / "config.json").exists():
        log.error("No config.json in %s", args.model_dir)
        return 1
    for tool in (args.llama_cpp_dir / "convert_hf_to_gguf.py", quantizer, llama_tokenize):
        if not tool.exists():
            log.error("Missing %s (see the installation steps in the module docstring).", tool)
            return 1

    name = args.name or args.model_dir.resolve().name
    out_dirs = {
        t: Path(f"{args.output_dir}-{t}") if args.per_type_dirs else args.output_dir
        for t in SUPPORTED_TYPES
    }
    out = {t: out_dirs[t] / f"{name}-{t}.gguf" for t in SUPPORTED_TYPES}
    types = list(dict.fromkeys(["BF16", *args.types]))  # the BF16 file is the source of the others
    for t in types:
        out_dirs[t].mkdir(parents=True, exist_ok=True)
    extra = []
    if mtp_declared_but_absent(args.model_dir):
        log.warning(
            "config.json declares MTP layers but the checkpoint has none: converting with --no-mtp."
        )
        extra = ["--no-mtp"]

    if is_spm_tokenizer(args.model_dir):
        spm_converter = Path(__file__).resolve().parent / "convert_hf_to_gguf_spm.py"
        if not spm_converter.exists():
            log.error("Metaspace BPE tokenizer needs %s, which is missing.", spm_converter)
            return 1
        log.info("Metaspace BPE tokenizer: converting with %s", spm_converter.name)
        converter = [sys.executable, spm_converter, "--llama-cpp-dir", args.llama_cpp_dir]
    else:
        log.info("Byte-level BPE tokenizer: converting with llama.cpp's convert_hf_to_gguf.py")
        converter = [sys.executable, args.llama_cpp_dir / "convert_hf_to_gguf.py"]

    for t in types:
        if t == "BF16":
            produce(
                out[t],
                lambda tmp: [
                    *converter,
                    args.model_dir,
                    "--outtype",
                    "bf16",
                    "--outfile",
                    tmp,
                    *extra,
                ],
                "convert BF16",
                args.overwrite,
            )
        else:
            produce(
                out[t],
                lambda tmp, t=t: [quantizer, out["BF16"], tmp, t, args.threads],
                f"quantize {t}",
                args.overwrite,
            )
        check_gguf(out[t])

    log.info("Files: %s", ", ".join(str(out[t]) for t in types))
    if not args.skip_tokenizer_check and not (args.model_dir / "tokenizer.json").exists():
        log.warning("No tokenizer.json in %s: skipping the tokenizer check.", args.model_dir)
        args.skip_tokenizer_check = True
    if not args.skip_tokenizer_check and not check_tokenizer(
        args.model_dir, out["BF16"], llama_tokenize
    ):
        log.error("GGUF tokenization differs from the Hugging Face tokenizer.")
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
