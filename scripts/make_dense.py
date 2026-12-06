"""Write every Qwen4 tensor that is neither a routed expert nor the PLE n-gram table, unchanged (bf16).

Routed experts come from the NVFP4 folder (qwen4_experts_path), the n-gram table from make_ple.py;
with both, make_variant.py --dense DIR --ple DIR needs no source shard at all.

  .venv/bin/python scripts/make_dense.py [OUT]   (default data/Qwen4-35B-A3B-dense)
"""

import json
import sys
import time
from collections import defaultdict
from pathlib import Path

from safetensors import safe_open
from safetensors.torch import save_file

SRC = Path("data/Qwen4-35B-A3B")
FILE_BYTES = 4 << 30


def is_dense(name):
    return ".ngram_embedding.shard_" not in name and not name.endswith(
        (".mlp.experts.gate_up_proj", ".mlp.experts.down_proj"))


def main():
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("data/Qwen4-35B-A3B-dense")
    out.mkdir(parents=True, exist_ok=True)
    wm = json.loads((SRC / "model.safetensors.index.json").read_text())["weight_map"]
    by_file = defaultdict(list)
    for n, f in wm.items():
        if is_dense(n):
            by_file[f].append(n)
    print(f"{sum(map(len, by_file.values()))} dense tensors from {len(by_file)} source shards", flush=True)

    t0, packs, cur, cur_bytes = time.time(), [], {}, 0
    for f, names in sorted(by_file.items()):
        with safe_open(SRC / f, "pt") as sf:
            for n in sorted(names):
                t = sf.get_tensor(n)
                nb = t.numel() * t.element_size()
                if cur and cur_bytes + nb > FILE_BYTES:
                    packs.append(cur)
                    cur, cur_bytes = {}, 0
                cur[n] = t
                cur_bytes += nb
    packs.append(cur)
    print(f"  read in {time.time() - t0:.0f}s", flush=True)

    new_map = {}
    for pi, tensors in enumerate(packs):
        fname = f"dense-{pi + 1:05d}-of-{len(packs):05d}.safetensors"
        save_file(tensors, out / fname, metadata={"format": "pt"})
        new_map.update({n: fname for n in tensors})
        print(f"  wrote {fname}: {len(tensors)} tensors ({time.time() - t0:.0f}s)", flush=True)
    total = sum((out / f).stat().st_size for f in set(new_map.values()))
    (out / "model.safetensors.index.json").write_text(json.dumps(
        {"metadata": {"total_size": total}, "weight_map": dict(sorted(new_map.items()))}, indent=2))
    print(f"done: {len(new_map)} tensors, {total / 2**30:.2f} GiB ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
