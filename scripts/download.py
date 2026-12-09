"""Download the default variant's weights from the Hub and compose the variant folder.

  .venv/bin/python scripts/download.py [MODELS_DIR]      (default ./models; `make download`)

Into MODELS_DIR:
  dismembered/   sorryhyun/qwen4-35b-a3b-dismembered: configs, tokenizer, nvfp4-experts/ (routed
                 experts, NVFP4), dense-int8/ (every other tensor, linears int8 ConvRot, no lm_head),
                 lm-head-int8/. The repo's bf16/ parts are not fetched.
  ple-fp8/       the PLE n-gram table from Qwen/Qwen4-35B-A3B-FP8 (fp8 e4m3 + per-tensor scale). Its
                 shards that also hold other tensors are cut down to the n-gram ones: the loader reads
                 every tensor of a file it is given, whatever the index says.
  qwen4-35b-a3b-nvfp4-int8/   the variant `make launch` serves: symlinks to the above, a merged index
                 and the config scripts/make_variant.py would write (--nvfp4-experts --ple --dense --lm-head).
Re-running skips what is already there. ~44 GB on disk; the first server start adds a 17 GiB expert cache.
"""

import json
import sys
from pathlib import Path

from huggingface_hub import hf_hub_download, snapshot_download
from safetensors import safe_open
from safetensors.torch import save_file

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_variant import INDEX, NVFP4_IGNORE  # noqa: E402

REPO = "sorryhyun/qwen4-35b-a3b-dismembered"
FP8_REPO = "Qwen/Qwen4-35B-A3B-FP8"
VARIANT = "qwen4-35b-a3b-nvfp4-int8"
PARTS = ("nvfp4-experts", "dense-int8", "lm-head-int8")
EXPERTS_INDEX = "experts.safetensors.index.json"


def is_ple(name):
    return ".ple_embedding.ngram_embedding." in name


def fetch_dismembered(models: Path) -> Path:
    d = models / "dismembered"
    print(f"== {REPO} -> {d}", flush=True)
    snapshot_download(REPO, local_dir=d, allow_patterns=["*.json", "*.py", "*.md", "*.model", "LICENSE",
                                                          "tokenizer-compat/*", *(f"{p}/*" for p in PARTS)])
    return d


def fetch_ple(models: Path) -> Path:
    d = models / "ple-fp8"
    if (d / INDEX).exists():
        print(f"== {d} already composed", flush=True)
        return d
    print(f"== {FP8_REPO} n-gram table -> {d}", flush=True)
    wm = json.loads(Path(hf_hub_download(FP8_REPO, INDEX, local_dir=d)).read_text())["weight_map"]
    files = sorted({f for n, f in wm.items() if is_ple(n)})
    snapshot_download(FP8_REPO, local_dir=d, allow_patterns=files)
    new_map = {}
    for f in files:
        with safe_open(d / f, "pt") as sf:
            names = list(sf.keys())
            ple = [n for n in names if is_ple(n)]
            if len(ple) < len(names):
                print(f"  {f}: keeping {len(ple)} of {len(names)} tensors", flush=True)
                out = f"ple-{f}"
                save_file({n: sf.get_tensor(n) for n in ple}, d / out, metadata={"format": "pt"})
            else:
                out = f
        if out != f:
            (d / f).unlink()
        new_map.update({n: out for n in ple})
    (d / INDEX).unlink()  # the source index names every tensor; the loader must see only ours
    (d / INDEX).write_text(json.dumps({"metadata": {}, "weight_map": dict(sorted(new_map.items()))}, indent=2))
    print(f"  {len(new_map)} n-gram tensors in {len(set(new_map.values()))} files", flush=True)
    return d


def link(out: Path, p: Path):
    dst = out / p.name
    if dst.is_symlink() or dst.exists():
        dst.unlink()
    dst.symlink_to(p.resolve())


def compose(models: Path, src: Path, ple: Path) -> Path:
    out = models / VARIANT
    out.mkdir(parents=True, exist_ok=True)
    for p in out.iterdir():
        if p.is_symlink() or p.name == INDEX:
            p.unlink()
    weight_dirs = [ple, src / "dense-int8", src / "lm-head-int8"]  # later folders win (lm_head)
    merged = {}
    for d in weight_dirs:
        for n, f in json.loads((d / INDEX).read_text())["weight_map"].items():
            merged[n] = d / f
    for f in sorted(set(merged.values())):
        link(out, f)
    for p in src.iterdir():
        if p.name in PARTS or p.name in ("config.json", ".cache", ".gitattributes") or p.name.startswith("bf16"):
            continue
        link(out, p)
    (out / INDEX).write_text(json.dumps(
        {"metadata": {}, "weight_map": {n: f.name for n, f in sorted(merged.items())}}, indent=2))

    int8ck = json.loads((src / "dense-int8" / INDEX).read_text())["metadata"]["int8ck"]
    assert int8ck, "dense-int8 index has no int8ck metadata"
    cfg = json.loads((src / "config.json").read_text())
    cfg["text_config"]["ple_embedding_dtype"] = "float8_e4m3fn"
    cfg["qwen4_experts_path"] = str((src / "nvfp4-experts").resolve())
    cfg["quantization_config"] = {
        "quant_method": "int8ck_nvfp4",
        "quant_algo": "W4A16_NVFP4",
        "group_size": 16,
        "ignore": NVFP4_IGNORE,
        "int8ck_serialized": True,
        "int8ck_lm_head": True,
    }
    (out / "config.json").write_text(json.dumps(cfg, indent=2))
    assert (src / "nvfp4-experts" / EXPERTS_INDEX).exists()
    print(f"== {out}: {len(merged)} tensors from {len(set(merged.values()))} files, experts from "
          f"{cfg['qwen4_experts_path']}", flush=True)
    return out


def main():
    models = Path(sys.argv[1] if len(sys.argv) > 1 else "models").resolve()
    models.mkdir(parents=True, exist_ok=True)
    src = fetch_dismembered(models)
    ple = fetch_ple(models)
    out = compose(models, src, ple)
    print(f"done. Serve it with: make launch MODEL={out}  (the default when MODELS={models})")


if __name__ == "__main__":
    main()
