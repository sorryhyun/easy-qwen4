"""Write the Qwen4 routed experts as 8-bit (fp8 e4m3 or int8) with one fp32 scale per output row.

Reads the bf16 experts of the source shards (11-31) and writes, per layer, the fused tensors the
loader maps onto FusedMoE (`gate_up_proj` -> w13_weight, `gate_up_proj_scale` -> w13_weight_scale,
same for `down_proj`):
  gate_up_proj        [E, 2I, H] float8_e4m3fn | int8      gate_up_proj_scale  [E, 2I, 1] fp32
  down_proj           [E, H, I]                             down_proj_scale     [E, H, 1]  fp32
Scale = row amax / 448 (fp8) or / 127 (int8, rounded, clamped to [-127, 127]): the layout
sglang's W8A8FP8MoEMethod / W8A8Int8MoEMethod read (per-channel weights, per-token dynamic
activations). The index is experts.safetensors.index.json, as `qwen4_experts_path` expects;
its metadata "experts_8bit" names the format for make_variant.py --experts8.

  .venv/bin/python scripts/make_experts_8bit.py {fp8,int8} [OUT] [--layers N]
  (default OUT data/Qwen4-35B-A3B-{FP8,INT8}-experts)
"""

import argparse
import json
import time
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

SRC = Path("data/Qwen4-35B-A3B")
INDEX = "experts.safetensors.index.json"
FP8_MAX = torch.finfo(torch.float8_e4m3fn).max  # 448
INT8_MAX = 127.0


def quantize(w: torch.Tensor, fmt: str):
    """Per-row (last dim) symmetric quantization of ``w`` [..., rows, cols]: (q, fp32 scale [..., rows, 1])."""
    wf = w.float()
    amax = wf.abs().amax(dim=-1, keepdim=True).clamp_min(1e-12)
    if fmt == "fp8":
        scale = amax / FP8_MAX
        q = (wf / scale).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn)
    elif fmt == "int8":
        scale = amax / INT8_MAX
        q = (wf / scale).round().clamp(-INT8_MAX, INT8_MAX).to(torch.int8)
    else:
        raise ValueError(fmt)
    return q, scale


def dequantize(q: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return q.float() * scale


def expert_names(wm, layers):
    names = sorted(
        (n for n in wm if n.endswith((".mlp.experts.gate_up_proj", ".mlp.experts.down_proj")) and "mtp" not in n),
        key=lambda n: (int(n.split(".layers.")[1].split(".")[0]), n),
    )
    if layers:
        names = [n for n in names if int(n.split(".layers.")[1].split(".")[0]) < layers]
    return names


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("fmt", choices=["fp8", "int8"])
    ap.add_argument("out", type=Path, nargs="?")
    ap.add_argument("--layers", type=int, default=0, help="first N layers only (smoke test)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    out = args.out or Path(f"data/Qwen4-35B-A3B-{args.fmt.upper()}-experts")
    out.mkdir(parents=True, exist_ok=True)

    wm = json.loads((SRC / "model.safetensors.index.json").read_text())["weight_map"]
    names = expert_names(wm, args.layers)
    by_layer = {}
    for n in names:
        by_layer.setdefault(int(n.split(".layers.")[1].split(".")[0]), []).append(n)
    print(f"{len(names)} expert tensors in {len(by_layer)} layers -> {out} ({args.fmt}, {args.device})", flush=True)

    t0, new_map = time.time(), {}
    for li, (layer, lnames) in enumerate(sorted(by_layer.items())):
        fname = f"experts-{args.fmt}-{li + 1:05d}-of-{len(by_layer):05d}.safetensors"
        tensors, errs = {}, []
        for n in lnames:
            with safe_open(SRC / wm[n], "pt") as sf:
                w = sf.get_tensor(n)
            q, scale = quantize(w.to(args.device), args.fmt)
            wf = w.to(args.device).float()
            errs.append(((dequantize(q, scale) - wf).norm() / wf.norm()).item())
            tensors[n] = q.cpu().contiguous()
            tensors[n + "_scale"] = scale.cpu().contiguous()
        save_file(tensors, out / fname, metadata={"format": "pt"})
        new_map.update({n: fname for n in tensors})
        print(f"  layer {layer}: rel err {' '.join(f'{e:.4f}' for e in errs)}  ({time.time() - t0:.0f}s)", flush=True)

    total = sum((out / f).stat().st_size for f in set(new_map.values()))
    (out / INDEX).write_text(json.dumps(
        {"metadata": {"total_size": total, "experts_8bit": args.fmt}, "weight_map": dict(sorted(new_map.items()))},
        indent=2))
    print(f"done: {len(new_map)} tensors, {total / 2**30:.1f} GiB ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
