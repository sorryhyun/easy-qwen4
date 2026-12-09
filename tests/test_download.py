"""scripts/download.py on a mock Hub: the PLE cut-down and the composed variant. No network, no GPU.

  .venv/bin/python tests/test_download.py
"""

import json
import sys
import tempfile
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import download  # noqa: E402

INDEX = download.INDEX
NG = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding."


def write_repo(root: Path, files: dict, extra: dict | None = None):
    root.mkdir(parents=True, exist_ok=True)
    wm = {}
    for f, tensors in files.items():
        save_file(tensors, root / f)
        wm.update({n: f for n in tensors})
    (root / INDEX).write_text(json.dumps({"metadata": extra or {}, "weight_map": wm}))


def main():
    with tempfile.TemporaryDirectory() as d:
        run(Path(d))


def run(tmp: Path):
    hub = tmp / "hub"
    t = lambda: torch.zeros(2, 2)  # noqa: E731
    # Qwen FP8: a pure n-gram shard (with the scale) and a mixed one.
    write_repo(hub / "fp8", {
        "model-00001-of-00033.safetensors": {NG + "shard_0.weight": t(), NG + "weight_scale": torch.ones(1)},
        "model-00011-of-00033.safetensors": {NG + "shard_1.weight": t(), "model.language_model.layers.3.mlp.x": t()},
        "model-00033-of-00033.safetensors": {"model.language_model.layers.1.ple.ple_embedding.ngram_heads_offsets": t()},
    })
    src = hub / "dismembered"
    (src).mkdir(parents=True)
    (src / "config.json").write_text(json.dumps({"text_config": {"num_hidden_layers": 40}}))
    (src / "tokenizer_config.json").write_text("{}")
    (src / "tokenizer-compat").mkdir()
    (src / "bf16").mkdir()
    write_repo(src / "dense-int8", {"dense-int8-00001-of-00001.safetensors": {
        "model.language_model.embed_tokens.weight": t(), "lm_head.weight": t()}}, {"int8ck": "convrot256-int8-rowscale"})
    write_repo(src / "lm-head-int8", {"lm-head-int8.safetensors": {"lm_head.weight": t()}})
    (src / "nvfp4-experts").mkdir()
    (src / "nvfp4-experts" / download.EXPERTS_INDEX).write_text("{}")

    def fake_hf_hub_download(repo, filename, local_dir):
        assert repo == download.FP8_REPO
        Path(local_dir).mkdir(parents=True, exist_ok=True)
        (Path(local_dir) / filename).write_bytes((hub / "fp8" / filename).read_bytes())
        return str(Path(local_dir) / filename)

    def fake_snapshot_download(repo, local_dir, allow_patterns):
        if repo == download.FP8_REPO:
            for f in allow_patterns:
                (Path(local_dir) / f).write_bytes((hub / "fp8" / f).read_bytes())
        else:
            assert repo == download.REPO and "bf16/*" not in allow_patterns
            Path(local_dir).parent.mkdir(parents=True, exist_ok=True)
            if not Path(local_dir).exists():
                Path(local_dir).symlink_to(src)

    download.hf_hub_download = fake_hf_hub_download
    download.snapshot_download = fake_snapshot_download
    models = tmp / "models"
    sys.argv = ["download.py", str(models)]
    download.main()

    ple = models / "ple-fp8"
    pmap = json.loads((ple / INDEX).read_text())["weight_map"]
    assert set(pmap) == {NG + "shard_0.weight", NG + "weight_scale", NG + "shard_1.weight"}, pmap
    assert pmap[NG + "shard_1.weight"] == "ple-model-00011-of-00033.safetensors"
    assert not (ple / "model-00011-of-00033.safetensors").exists()
    with safe_open(ple / "ple-model-00011-of-00033.safetensors", "pt") as sf:
        assert list(sf.keys()) == [NG + "shard_1.weight"]

    out = models / download.VARIANT
    vmap = json.loads((out / INDEX).read_text())["weight_map"]
    assert vmap["lm_head.weight"] == "lm-head-int8.safetensors", vmap  # --lm-head wins over dense
    for f in set(vmap.values()):
        assert (out / f).is_symlink() and (out / f).exists(), f
    names = {p.name for p in out.iterdir()}
    assert "tokenizer-compat" in names and "tokenizer_config.json" in names
    assert not names & {"bf16", "dense-int8", "nvfp4-experts", "lm-head-int8"}, names
    cfg = json.loads((out / "config.json").read_text())
    q = cfg["quantization_config"]
    assert q["quant_method"] == "int8ck_nvfp4" and q["int8ck_serialized"] and q["int8ck_lm_head"]
    assert cfg["text_config"]["ple_embedding_dtype"] == "float8_e4m3fn"
    assert Path(cfg["qwen4_experts_path"]).is_absolute() and Path(cfg["qwen4_experts_path"]).name == "nvfp4-experts"

    download.main()  # idempotent: PLE already composed, variant relinked
    assert json.loads((out / INDEX).read_text())["weight_map"] == vmap
    print("ok")


if __name__ == "__main__":
    main()
