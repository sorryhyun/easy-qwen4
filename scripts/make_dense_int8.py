"""Write make_dense.py's folder with the int8ck targets stored int8 (SGLang `int8ck_nvfp4`, serialized).

Each target `X.weight` [N, K] bf16 becomes `X.weight` int8 (rotated per 256 columns along K) and
`X.weight_scale` fp32 [N, 1], with sglang's own quantize_convrot_int8. Loading it matches quantizing
the bf16 folder at load up to fp32 rounding: the loader merges q/k/v etc., and the rotation matmul
rounds by shape (~1 ulp on a few scales). Targets are chosen by sglang's is_int8_target on the module
name the loader maps each tensor to; every other tensor is copied unchanged, except `lm_head.weight`,
which is left out: it is stored int8 on its own by make_lm_head_int8.py (make_variant.py --lm-head).
The index metadata carries "int8ck", which make_variant.py --dense reads to declare the checkpoint
serialized.

  .venv/bin/python scripts/make_dense_int8.py [--src DIR] [--out DIR]
"""

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from sglang.srt.layers.quantization.int8ck import CONVROT_GROUP, is_int8_target, quantize_convrot_int8

SRC = Path("data/Qwen4-35B-A3B-dense")
OUT = Path("data/Qwen4-35B-A3B-dense-int8")
INDEX = "model.safetensors.index.json"
LEFT_OUT = ("lm_head.weight",)
FILE_BYTES = 4 << 30
FORMAT = f"convrot{CONVROT_GROUP}-int8-rowscale"
# Checkpoint module -> the merged SGLang module it loads into (qwen4_exp.load_weights' stacked mapping).
MERGED = {"q_proj": "qkv_proj", "k_proj": "qkv_proj", "v_proj": "qkv_proj",
          "gate_proj": "gate_up_proj", "up_proj": "gate_up_proj",
          "in_proj_qkv": "in_proj_qkvz", "in_proj_z": "in_proj_qkvz"}


def module_prefix(name: str) -> str | None:
    """`a.b.q_proj.weight` -> `a.b.qkv_proj`; None for tensors that are not a linear's weight."""
    if not name.endswith(".weight"):
        return None
    parts = name.removesuffix(".weight").split(".")
    parts[-1] = MERGED.get(parts[-1], parts[-1])
    return ".".join(parts)


def is_target(name: str) -> bool:
    prefix = module_prefix(name)
    return prefix is not None and is_int8_target(prefix)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, default=SRC)
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    wm = {n: f for n, f in json.loads((a.src / INDEX).read_text())["weight_map"].items() if n not in LEFT_OUT}
    for old in a.out.glob("dense-int8-*.safetensors"):  # a rerun may pack into fewer files
        old.unlink()
    by_file = defaultdict(list)
    for n, f in wm.items():
        by_file[f].append(n)
    targets = sorted(n for n in wm if is_target(n))
    print(f"{len(wm)} tensors, {len(targets)} int8 targets", flush=True)

    t0, packs, cur, cur_bytes, done = time.time(), [], {}, 0, 0
    for f, names in sorted(by_file.items()):
        with safe_open(a.src / f, "pt") as sf:
            for n in sorted(names):
                t = sf.get_tensor(n)
                if is_target(n):
                    q, scale = quantize_convrot_int8(t.to("cuda", torch.bfloat16))
                    out = {n: q.cpu(), n.removesuffix(".weight") + ".weight_scale": scale.cpu()}
                    done += 1
                else:
                    out = {n: t}
                nb = sum(x.numel() * x.element_size() for x in out.values())
                if cur and cur_bytes + nb > FILE_BYTES:
                    packs.append(cur)
                    cur, cur_bytes = {}, 0
                cur.update(out)
                cur_bytes += nb
    packs.append(cur)
    assert done == len(targets), (done, len(targets))
    print(f"  read + quantized in {time.time() - t0:.0f}s", flush=True)

    new_map = {}
    for pi, tensors in enumerate(packs):
        fname = f"dense-int8-{pi + 1:05d}-of-{len(packs):05d}.safetensors"
        save_file(tensors, a.out / fname, metadata={"format": "pt"})
        new_map.update({n: fname for n in tensors})
        print(f"  wrote {fname}: {len(tensors)} tensors ({time.time() - t0:.0f}s)", flush=True)
    total = sum((a.out / f).stat().st_size for f in set(new_map.values()))
    (a.out / INDEX).write_text(json.dumps(
        {"metadata": {"total_size": total, "int8ck": FORMAT, "int8ck_targets": len(targets)},
         "weight_map": dict(sorted(new_map.items()))}, indent=2))
    print(f"done: {len(new_map)} tensors ({len(targets)} int8 + scales), {total / 2**30:.2f} GiB "
          f"({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
