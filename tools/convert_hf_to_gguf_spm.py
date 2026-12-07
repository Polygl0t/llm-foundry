"""Run llama.cpp's convert_hf_to_gguf.py with a Tucano-compatible (i.e., SentencePiece) tokenizer export.

The Tucano tokenizer is a SentencePiece-style BPE (Metaspace pre-tokenizer, byte fallback,
no byte-level regex). convert_hf_to_gguf.py only knows byte-level BPE hashes, so it aborts with
"BPE pre-tokenizer was not recognized". This runner replaces `set_vocab` of the model class
with an exporter that writes the vocab and BPE merges in llama.cpp's SPM-style BPE layout
(the one used for Sarvam), so llama.cpp tokenizes like the Hugging Face tokenizer.
Models whose tokenizer.json has no Metaspace pre-tokenizer go through the stock converter unchanged.

Usually called by convert_gguf.py, which also quantizes and checks the tokenizer.

Installation: needs a llama.cpp checkout plus the Python packages of the stock converter
(torch, transformers, safetensors, sentencepiece, protobuf, numpy, and `gguf` from
llama.cpp/gguf-py). This script patches llama.cpp internals (`conversion` package,
`get_model_class`, `set_vocab`), so it is tested only against commit
5e4fda8ed04607671e9a993a7f029515620c0989. See the installation steps in convert_gguf.py.

Usage:
    python convert_hf_to_gguf_spm.py --llama-cpp-dir DIR MODEL_DIR --outtype bf16 --outfile model-BF16.gguf

All arguments except --llama-cpp-dir are forwarded to llama.cpp's convert_hf_to_gguf.py
(e.g. --no-mtp). MODEL_DIR must be an existing folder.
"""

import argparse
import json
import re
import sys
from pathlib import Path

BYTE_TOKEN = re.compile(r"^<0x[0-9A-Fa-f]{2}>$")

# gguf.TokenType values
NORMAL, UNKNOWN, CONTROL, USER_DEFINED, UNUSED, BYTE = 1, 2, 3, 4, 5, 6


def is_spm_tokenizer(model_dir: Path) -> bool:
    """True for a BPE tokenizer.json that uses a Metaspace pre-tokenizer."""
    path = model_dir / "tokenizer.json"
    if not path.is_file():
        return False
    pre = json.loads(path.read_text(encoding="utf-8")).get("pre_tokenizer") or {}
    pres = pre.get("pretokenizers", [pre])
    return any(p.get("type") == "Metaspace" for p in pres)


def make_set_vocab(gguf):
    def set_vocab(self) -> None:
        tok = json.loads((self.dir_model / "tokenizer.json").read_text(encoding="utf-8"))
        model = tok["model"]
        vocab: dict = model["vocab"]
        added = {t["id"]: t for t in tok["added_tokens"]}

        n_vocab = max(
            self.hparams.get("vocab_size", 0), max(vocab.values()) + 1, max(added, default=-1) + 1
        )
        by_id = {i: t for t, i in vocab.items()}
        by_id.update({i: t["content"] for i, t in added.items()})

        tokens, types = [], []
        for i in range(n_vocab):
            text = by_id.get(i)
            if text is None:
                tokens.append(f"[PAD{i}]")
                types.append(UNUSED)
                continue
            tokens.append(text)
            if text == model.get("unk_token"):
                types.append(UNKNOWN)
            elif BYTE_TOKEN.match(text):
                types.append(BYTE)
            elif i in added:
                types.append(CONTROL if added[i].get("special") else USER_DEFINED)
            else:
                types.append(NORMAL)

        w = self.gguf_writer
        # "sarvam-moe" is llama.cpp's SPM-style BPE: spaces -> U+2581, merges by rank over each
        # newline-delimited chunk, <0xXX> byte fallback, no forced BOS. Merges keep the HF behaviour
        # exact: vocab entries that no merge produces (here, multi-digit numbers) are never emitted.
        w.add_tokenizer_model("gpt2")
        w.add_tokenizer_pre("sarvam-moe")
        w.add_token_list(tokens)
        w.add_token_types(types)
        w.add_add_bos_token(False)  # the HF post-processor adds nothing
        w.add_add_eos_token(False)
        gguf.SpecialVocab(self.dir_model, load_merges=True).add_to_gguf(w)

    return set_vocab


def main() -> None:
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument("--llama-cpp-dir", type=Path, required=True)
    ns, rest = p.parse_known_args()
    llama_dir = ns.llama_cpp_dir.resolve()
    sys.path.insert(0, str(llama_dir))
    sys.path.insert(0, str(llama_dir / "gguf-py"))

    import convert_hf_to_gguf as converter
    import gguf
    from conversion import get_model_class
    from conversion.base import ModelType, get_model_architecture

    model_dir = next((Path(a) for a in rest if Path(a).is_dir()), None)
    if model_dir is None:
        sys.exit("convert_hf_to_gguf_spm.py: MODEL_DIR argument not found")

    if is_spm_tokenizer(model_dir):
        hparams = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
        cls = get_model_class(get_model_architecture(hparams, ModelType.TEXT))
        cls.set_vocab = make_set_vocab(gguf)
        print(
            f"[spm-vocab] Metaspace BPE tokenizer: patched {cls.__name__}.set_vocab",
            file=sys.stderr,
        )

    sys.argv = [str(llama_dir / "convert_hf_to_gguf.py"), *rest]
    converter.main()


if __name__ == "__main__":
    main()
