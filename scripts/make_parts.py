"""Rewrite make_dense.py's bf16 folder as one safetensors file per part, for the private Hub repo.

The int8ck targets (make_dense_int8.is_target) go to one file per module group: `proj_gdn`,
`proj_attn` (with the indexer), `proj_shared_expert`, `proj_ple`. The rest: `lm_head`,
`embed_tokens`, `vision`, `mtp`, `layers_rest` (router, norms, hyper-connection mixers,
in_proj_a/b, conv1d, PLE small buffers). Values are copied unchanged into OUT/bf16/, with one
model.safetensors.index.json there; config and tokenizer files from the source checkpoint go to OUT.

  .venv/bin/python scripts/make_parts.py [--src DIR] [--out DIR]
"""

import argparse
import json
import shutil
import sys
import time
from collections import defaultdict
from pathlib import Path

from safetensors import safe_open
from safetensors.torch import save_file

sys.path.insert(0, str(Path(__file__).parent))
from make_dense_int8 import is_target  # noqa: E402

SRC = Path("data/Qwen4-35B-A3B-dense")
OUT = Path("data/Qwen4-35B-A3B-parts")
PROJ_GROUPS = (("linear_attn.", "proj_gdn"), ("self_attn.", "proj_attn"),
               ("mlp.shared_expert.", "proj_shared_expert"), (".ple.", "proj_ple"))
CKPT = Path("data/Qwen4-35B-A3B")
INDEX = "model.safetensors.index.json"
CKPT_FILES = ("config.json", "configuration.json", "generation_config.json", "LICENSE",
              "preprocessor_config.json", "processor_config.json", "video_preprocessor_config.json",
              "processing_qwen4.py", "encoding_qwen4.py", "qwen4_detector.py", "tokenization_qwen4.py",
              "tokenizer_config.json", "tiktoken.model", "README-tokenizer.md", "tokenizer-compat")


def part_of(name: str) -> str:
    if name == "lm_head.weight":
        return "lm_head"
    if name == "model.language_model.embed_tokens.weight":
        return "embed_tokens"
    if name.startswith("model.visual."):
        return "vision"
    if name.startswith("mtp."):
        return "mtp"
    if is_target(name):
        return next(part for key, part in PROJ_GROUPS if key in name)
    return "layers_rest"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, default=SRC)
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args()
    wdir = a.out / "bf16"
    wdir.mkdir(parents=True, exist_ok=True)
    wm = json.loads((a.src / INDEX).read_text())["weight_map"]
    by_part = defaultdict(list)
    for n in wm:
        by_part[part_of(n)].append(n)
    print({p: len(ns) for p, ns in sorted(by_part.items())}, flush=True)

    t0, new_map = time.time(), {}
    for part, names in sorted(by_part.items()):
        tensors = {}
        for n in sorted(names):
            with safe_open(a.src / wm[n], "pt") as sf:
                tensors[n] = sf.get_tensor(n)
        fname = f"{part}.safetensors"
        save_file(tensors, wdir / fname, metadata={"format": "pt"})
        new_map.update({n: fname for n in tensors})
        nb = sum(t.numel() * t.element_size() for t in tensors.values())
        print(f"  {fname}: {len(tensors)} tensors, {nb / 2**30:.2f} GiB ({time.time() - t0:.0f}s)", flush=True)
    total = sum((wdir / f).stat().st_size for f in set(new_map.values()))
    (wdir / INDEX).write_text(json.dumps(
        {"metadata": {"total_size": total}, "weight_map": dict(sorted(new_map.items()))}, indent=2))
    for f in CKPT_FILES:
        src = CKPT / f
        if src.is_dir():
            shutil.copytree(src, a.out / f, dirs_exist_ok=True)
        elif src.exists():
            shutil.copy2(src, a.out / f)
    print(f"done: {len(new_map)} tensors, {total / 2**30:.2f} GiB ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
