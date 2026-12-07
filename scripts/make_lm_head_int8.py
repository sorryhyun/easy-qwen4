"""Write the lm_head stored int8 (SGLang `int8ck_nvfp4` with `int8ck_lm_head`), as its own folder.

`lm_head.weight` [V, K] bf16 from make_dense.py's folder becomes `lm_head.weight` int8 (rotated per
256 columns along K) and `lm_head.weight_scale` fp32 [V, 1], with sglang's own quantize_convrot_int8,
as make_dense_int8.py does for the dense targets. make_variant.py --lm-head DIR maps lm_head to it
and declares `int8ck_lm_head`; it needs an int8ck --dense folder (the variant is serialized).

  .venv/bin/python scripts/make_lm_head_int8.py [--src DIR] [--out DIR]
"""

import argparse
import json
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from sglang.srt.layers.quantization.int8ck import CONVROT_GROUP, quantize_convrot_int8

SRC = Path("data/Qwen4-35B-A3B-dense")
OUT = Path("data/Qwen4-35B-A3B-lm-head-int8")
INDEX = "model.safetensors.index.json"
NAME = "lm_head.weight"
FILE = "lm-head-int8.safetensors"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, default=SRC)
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    f = json.loads((a.src / INDEX).read_text())["weight_map"][NAME]
    with safe_open(a.src / f, "pt") as sf:
        w = sf.get_tensor(NAME)
    assert w.dtype == torch.bfloat16 and w.shape[1] % CONVROT_GROUP == 0, (w.dtype, w.shape)
    q, scale = quantize_convrot_int8(w.to("cuda"))
    tensors = {NAME: q.cpu(), "lm_head.weight_scale": scale.cpu()}
    save_file(tensors, a.out / FILE, metadata={"format": "pt"})
    total = (a.out / FILE).stat().st_size
    (a.out / INDEX).write_text(json.dumps(
        {"metadata": {"total_size": total, "int8ck_lm_head": f"convrot{CONVROT_GROUP}-int8-rowscale"},
         "weight_map": {n: FILE for n in sorted(tensors)}}, indent=2))
    print(f"{a.out / FILE}: lm_head {tuple(w.shape)} -> int8 + scale, {total / 2**30:.2f} GiB")


if __name__ == "__main__":
    main()
