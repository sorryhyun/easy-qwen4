"""Write the Qwen4 PLE n-gram table as float8_e4m3fn safetensors (plain cast, no scale).

No weight_scale is stored: source shard 11 still holds 8 bf16 n-gram shards that the loader reads
too (it loads every tensor in a file, whatever the index says), and those get the same plain cast
at load, so the duplicates agree. amax is 2.3, so a scale would only gain 0.0268 -> 0.0265 rel err.
Tensor names match the source; make_variant.py --ple DIR merges the index.

  .venv/bin/python scripts/make_ple.py [OUT]   (default data/Qwen4-35B-A3B-PLE-fp8)
"""

import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

SRC = Path("data/Qwen4-35B-A3B")
SHARDS_PER_FILE = 16


def shard_idx(name):
    return int(name.rsplit("shard_", 1)[1].split(".")[0])


def main():
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("data/Qwen4-35B-A3B-PLE-fp8")
    out.mkdir(parents=True, exist_ok=True)
    wm = json.loads((SRC / "model.safetensors.index.json").read_text())["weight_map"]
    ngram = sorted((n for n in wm if ".ngram_embedding.shard_" in n), key=shard_idx)
    groups = [ngram[i : i + SHARDS_PER_FILE] for i in range(0, len(ngram), SHARDS_PER_FILE)]
    print(f"{len(ngram)} n-gram shards -> {len(groups)} files in {out}", flush=True)

    t0, new_map, err = time.time(), {}, None
    for gi, names in enumerate(groups):
        fname = f"ple-fp8-{gi + 1:05d}-of-{len(groups):05d}.safetensors"
        by_file = defaultdict(list)
        for n in names:
            by_file[wm[n]].append(n)
        tensors = {}
        for f, fnames in sorted(by_file.items()):
            with safe_open(SRC / f, "pt") as sf:
                for n in fnames:
                    w = sf.get_tensor(n)
                    tensors[n] = w.to(torch.float8_e4m3fn)
                    if err is None:
                        wf = w.float()
                        err = ((tensors[n].float() - wf).norm() / wf.norm()).item()
                        print(f"  rel err {n.rsplit('.', 2)[-2]}: {err:.4f}", flush=True)
        save_file(tensors, out / fname, metadata={"format": "pt"})
        new_map.update({n: fname for n in tensors})
        print(f"  wrote {fname} ({time.time() - t0:.0f}s)", flush=True)

    total = sum((out / f).stat().st_size for f in set(new_map.values()))
    (out / "model.safetensors.index.json").write_text(json.dumps(
        {"metadata": {"total_size": total}, "weight_map": dict(sorted(new_map.items()))}, indent=2))
    print(f"done: {len(new_map)} tensors, {total / 2**30:.1f} GiB ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
