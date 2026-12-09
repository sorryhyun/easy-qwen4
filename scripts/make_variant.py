"""Make a Qwen4 model folder variant: symlinks to every source file, a rewritten config.json.

  --layers N        keep the first N decoder layers (layer_types truncated); loader skips the rest
  --nvfp4-experts   routed experts from the NVFP4 folder (W4A16_NVFP4, all dense layers excluded)
  --experts8 DIR    routed experts from DIR instead (make_experts_8bit.py output, fp8 or int8 per
                    row, triton W8A8 MoE); needs an int8ck --dense, sets `int8ck_experts`
  --ple-fp8         n-gram table stored fp8 (cast from the bf16 shards at load)
  --ple DIR         n-gram table from DIR (make_ple.py output, already fp8); implies --ple-fp8
  --dense DIR       every other non-expert tensor from DIR (scripts/make_dense.py output); a
                    make_dense_int8.py folder (index metadata "int8ck") makes the variant
                    `int8ck_nvfp4` serialized, which SGLang selects without --quantization
  --lm-head DIR     lm_head from DIR (make_lm_head_int8.py output, int8). An int8ck --dense holds no
                    lm_head: without this flag the bf16 head comes from the source shard
  A source shard is linked only if it still holds a tensor nothing else provides (routed experts
  count as provided with --nvfp4-experts); the index is merged.

  .venv/bin/python scripts/make_variant.py OUT [--layers 4] [--nvfp4-experts | --experts8 DIR] [--ple-fp8 | --ple DIR] [--dense DIR] [--lm-head DIR]
"""

import argparse
import json
from pathlib import Path

SRC = Path("data/Qwen4-35B-A3B")
EXPERTS = Path("data/Qwen4-35B-A3B-NVFP4-experts")
INDEX = "model.safetensors.index.json"
SKIP = ("config.json", "analysis", "analysis.md", "sglang.md", ".cache")

# Everything that goes through quant_config.get_quant_method but must stay bf16.
# Patterns are matched against the full prefix and against each dotted part.
NVFP4_IGNORE = ["*proj*", "lm_head", "visual*", "*shared_expert*", "mtp*"]


def link(out: Path, p: Path):
    dst = out / p.name
    if dst.is_symlink() or dst.exists():
        dst.unlink()
    dst.symlink_to(p.resolve())


def is_expert(name):
    return name.endswith((".mlp.experts.gate_up_proj", ".mlp.experts.down_proj"))


def link_weights(out: Path, extra_dirs, drop_experts: bool):
    """Link the extra weight folders plus the source shards still needed; returns the merged index."""
    src_map = json.loads((SRC / INDEX).read_text())["weight_map"]
    extra = {}
    for d in extra_dirs:
        for n, f in json.loads((d / INDEX).read_text())["weight_map"].items():
            extra[n] = d / f
    kept = {f for n, f in src_map.items() if n not in extra and not (drop_experts and is_expert(n))}
    for p in SRC.iterdir():
        if p.name in SKIP or p.name == INDEX or (p.suffix == ".safetensors" and p.name not in kept):
            continue
        link(out, p)
    for f in sorted(set(extra.values())):
        link(out, f)
    merged = {n: f for n, f in src_map.items() if f in kept}
    merged.update({n: f.name for n, f in extra.items()})
    (out / INDEX).write_text(json.dumps({"metadata": {}, "weight_map": dict(sorted(merged.items()))}, indent=2))
    return sorted(kept), len(set(extra.values()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--layers", type=int, default=0)
    ap.add_argument("--nvfp4-experts", action="store_true")
    ap.add_argument("--experts8", type=Path)
    ap.add_argument("--ple-fp8", action="store_true")
    ap.add_argument("--ple", type=Path)
    ap.add_argument("--dense", type=Path)
    ap.add_argument("--lm-head", type=Path)
    args = ap.parse_args()
    if args.ple:
        args.ple_fp8 = True
    experts8 = None
    if args.experts8:
        if args.nvfp4_experts:
            raise SystemExit("--experts8 and --nvfp4-experts are exclusive")
        experts8 = json.loads((args.experts8 / "experts.safetensors.index.json").read_text())["metadata"]["experts_8bit"]
        args.nvfp4_experts = True  # the same layout otherwise: experts from a second folder

    out: Path = args.out
    out.mkdir(parents=True, exist_ok=True)
    for p in out.iterdir():
        if p.is_symlink() or p.name == INDEX:
            p.unlink()
    # Later folders win: --lm-head maps lm_head over --dense's.
    extra_dirs = [d for d in (args.ple, args.dense, args.lm_head) if d]
    if extra_dirs or args.nvfp4_experts:
        kept, n_extra = link_weights(out, extra_dirs, drop_experts=args.nvfp4_experts)
        print(f"weights: {n_extra} files from {[str(d) for d in extra_dirs]} + source shards {kept}")
    else:
        for p in SRC.iterdir():
            if p.name not in SKIP:
                link(out, p)

    cfg = json.loads((SRC / "config.json").read_text())
    tc = cfg["text_config"]
    if args.layers:
        tc["num_hidden_layers"] = args.layers
        tc["layer_types"] = tc["layer_types"][: args.layers]
    if args.ple_fp8:
        tc["ple_embedding_dtype"] = "float8_e4m3fn"
    int8ck = args.dense and json.loads((args.dense / INDEX).read_text())["metadata"].get("int8ck")
    if args.lm_head and not int8ck:
        raise SystemExit("--lm-head needs an int8ck --dense folder (make_dense_int8.py)")
    if int8ck and not args.nvfp4_experts:
        raise SystemExit(f"{args.dense} is int8ck ({int8ck}): it needs --nvfp4-experts")
    if args.nvfp4_experts:
        cfg["qwen4_experts_path"] = str((args.experts8 or EXPERTS).resolve())
        cfg["quantization_config"] = {
            "quant_method": "int8ck_nvfp4" if int8ck else "modelopt",
            "quant_algo": "W4A16_NVFP4",
            "group_size": 16,
            "ignore": NVFP4_IGNORE,
        }
        if int8ck:
            cfg["quantization_config"]["int8ck_serialized"] = True
        if args.lm_head:
            cfg["quantization_config"]["int8ck_lm_head"] = True
        if experts8:
            if not int8ck:
                raise SystemExit("--experts8 needs an int8ck --dense folder (make_dense_int8.py)")
            cfg["quantization_config"]["int8ck_experts"] = experts8
    (out / "config.json").write_text(json.dumps(cfg, indent=2))
    print(f"{out}: layers={tc['num_hidden_layers']} nvfp4={args.nvfp4_experts and not experts8} experts8={experts8} ple_fp8={args.ple_fp8} "
          f"ple={args.ple} dense={args.dense} int8ck={int8ck or None} lm_head={args.lm_head}")


if __name__ == "__main__":
    main()
