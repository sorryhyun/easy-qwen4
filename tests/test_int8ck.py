"""Unit test for sglang-src layers/quantization/int8ck.py (--quantization int8ck_nvfp4), no server.

1. CLI resolution: `--quantization int8ck_nvfp4` on the variant's ModelOpt config gives an
   Int8CkNvFp4Config with W4A16 NVFP4 experts.
2. Target prefixes: every dense target is int8, everything left bf16 on purpose is not.
3. Real weights (layer 0 GDN + shared expert, layer 3 attention + indexer, the PLE layer):
   int8_linear vs the bf16 matmul, gaussian and outlier-channel activations.
4. SGLang layers built with the config (merged gate_up, row-parallel down): shard loading,
   process_weights_after_loading, forward, and CUDA graph capture/replay at M=1 and 4.
5. Serialized checkpoints (scripts/make_dense_int8.py): a config with quant_method int8ck_nvfp4
   selects the method without the flag; the script picks the expected 262 tensors; int8 + scale
   shards through the GDN packed qkvz loader and the QKV loader land exactly where the shards
   belong, and within fp32 rounding of quantizing the merged weight at load (the rotation matmul
   rounds by shape: ~1 ulp on a few scales); a bf16 tensor into a serialized param raises.

  .venv/bin/python tests/test_int8ck.py [--model DIR] [--dense DIR]
"""

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open

MODEL = "data/qwen4-variants/nvfp4-ple-dense"
DENSE = "data/Qwen4-35B-A3B-dense"
LM = "model.language_model.layers"
# Arbitrary bound on random-activation rel err; bf16 alone gives ~0.002, int8 ~0.012 on gaussian.
MAX_REL_ERR = 0.03


def check_resolution(model_dir):
    from sglang.srt.configs.model_config import ModelConfig
    from sglang.srt.layers.quantization.int8ck import Int8CkNvFp4Config
    from sglang.srt.server_args import ServerArgs

    hf_quant = json.loads((Path(model_dir) / "config.json").read_text())["quantization_config"]
    args = ServerArgs(model_path=model_dir, quantization="int8ck_nvfp4", trust_remote_code=True)
    mc = ModelConfig.from_server_args(args)
    assert mc.quantization == "int8ck_nvfp4", mc.quantization
    cfg = Int8CkNvFp4Config.from_config(dict(hf_quant))
    assert cfg.is_w4a16 and cfg.is_checkpoint_nvfp4_serialized and cfg.group_size == 16
    print("resolution ok:", mc.quantization, "w4a16", cfg.is_w4a16)
    return cfg


def check_prefixes():
    from sglang.srt.layers.quantization.int8ck import is_int8_target

    p = "model.language_model.layers"
    yes = [f"{p}.0.linear_attn.in_proj_qkvz", f"{p}.0.linear_attn.out_proj",
           f"{p}.3.self_attn.qkv_proj", f"{p}.3.self_attn.o_proj",
           f"{p}.3.self_attn.indexer.index_qk_proj",
           f"{p}.0.mlp.shared_expert.gate_up_proj", f"{p}.0.mlp.shared_expert.down_proj",
           f"{p}.1.ple.key_proj", f"{p}.1.ple.value_proj"]
    no = [f"{p}.0.linear_attn.in_proj_ba", f"{p}.0.mlp.gate", f"{p}.0.mlp.shared_expert_gate",
          f"{p}.0.attn_hyper_connection.input_mix_weight_down", "lm_head",
          "model.visual.blocks.0.attn.qkv_proj", "mtp.layers.0.self_attn.qkv_proj"]
    bad = [x for x in yes if not is_int8_target(x)] + [x for x in no if is_int8_target(x)]
    assert not bad, bad
    print(f"prefixes ok: {len(yes)} targets, {len(no)} non-targets")


class Dense:
    def __init__(self, folder):
        self.folder = Path(folder)
        self.map = json.loads((self.folder / "model.safetensors.index.json").read_text())["weight_map"]

    def get(self, name):
        with safe_open(self.folder / self.map[name], "pt", device="cuda") as f:
            return f.get_tensor(name)

    def find(self, suffix):
        return sorted(k for k in self.map if k.endswith(suffix) and k.startswith(LM))


def rel(a, ref):
    return ((a.float() - ref).norm() / ref.norm()).item()


def acts(m, k, outliers):
    x = torch.randn(m, k, device="cuda")
    if outliers:  # a few channels 20x larger, as in real residual streams
        x[:, torch.randperm(k, device="cuda")[: max(1, k // 256)]] *= 20
    return x.to(torch.bfloat16)


def check_real_weights(dense):
    import comfy_kitchen as ck
    from sglang.srt.layers.quantization.int8ck import CONVROT_GROUP, quantize_convrot_int8

    ple = dense.find(".ple.key_proj.weight")[0].split(".ple.")[0]
    names = [f"{LM}.0.linear_attn.{n}.weight" for n in ("in_proj_qkv", "in_proj_z", "out_proj")]
    names += [f"{LM}.0.mlp.shared_expert.{n}.weight" for n in ("gate_proj", "up_proj", "down_proj")]
    names += [f"{LM}.3.self_attn.{n}.weight" for n in ("q_proj", "k_proj", "v_proj", "o_proj")]
    names += [f"{LM}.3.self_attn.indexer.index_qk_proj.weight"]
    names += [f"{ple}.ple.key_proj.weight", f"{ple}.ple.value_proj.weight"]
    worst = 0.0
    for name in names:
        w = dense.get(name).to(torch.bfloat16)
        q, s = quantize_convrot_int8(w)
        werr = rel((q.float() * s), _rot(w))
        errs = []
        for outliers in (False, True):
            x = acts(64, w.shape[1], outliers)
            ref = x.float() @ w.float().T
            y = ck.int8_linear(x, q, s, convrot=True, convrot_groupsize=CONVROT_GROUP)
            errs.append(rel(y, ref))
        worst = max(worst, errs[0])
        short = name.removeprefix(LM + ".").removesuffix(".weight")
        print(f"  {short:42s} {tuple(w.shape)!s:14s} w {werr:.4f}  y gauss {errs[0]:.4f}  y outlier {errs[1]:.4f}")
    assert worst < MAX_REL_ERR, worst
    print(f"real weights ok: worst gaussian rel err {worst:.4f}")


def _rot(w):
    from comfy_kitchen.backends.eager.quantization import rotate_int8_convrot_weight

    return rotate_int8_convrot_weight(w.float(), 256)


def init_parallel():
    from sglang.srt.distributed import init_distributed_environment, initialize_model_parallel
    from sglang.srt.distributed.parallel_state import monkey_patch_vllm_parallel_state
    from sglang.test.test_utils import publish_build_topology

    init_distributed_environment(backend="nccl", world_size=1, rank=0, local_rank=0,
                                 distributed_init_method="tcp://127.0.0.1:29655")
    publish_build_topology(tp_size=1)
    initialize_model_parallel()
    monkey_patch_vllm_parallel_state()


def check_layers(cfg, dense):
    from sglang.srt.layers.linear import MergedColumnParallelLinear, RowParallelLinear
    from sglang.srt.layers.quantization.int8ck import CkInt8LinearMethod

    pre = f"{LM}.0.mlp.shared_expert"
    gate, up, down = (dense.get(f"{pre}.{n}.weight") for n in ("gate_proj", "up_proj", "down_proj"))
    inter, hidden = gate.shape
    with torch.device("cuda"):
        gate_up = MergedColumnParallelLinear(hidden, [inter, inter], bias=False, quant_config=cfg,
                                             prefix=f"{pre}.gate_up_proj")
        down_l = RowParallelLinear(inter, hidden, bias=False, quant_config=cfg,
                                   reduce_results=False, prefix=f"{pre}.down_proj")
    for layer in (gate_up, down_l):
        assert isinstance(layer.quant_method, CkInt8LinearMethod), type(layer.quant_method)
    gate_up.weight.weight_loader(gate_up.weight, gate, 0)
    gate_up.weight.weight_loader(gate_up.weight, up, 1)
    down_l.weight.weight_loader(down_l.weight, down)
    for layer in (gate_up, down_l):
        layer.quant_method.process_weights_after_loading(layer)
        assert layer.weight.dtype == torch.int8 and layer.weight_scale.shape == (layer.weight.shape[0], 1)

    def mlp(x):
        gu, _ = gate_up(x)
        g, u = gu.chunk(2, dim=-1)
        y, _ = down_l(F.silu(g) * u)
        return y

    def ref_mlp(x):
        g, u = F.linear(x, gate), F.linear(x, up)
        return F.linear(F.silu(g) * u, down).float()

    for m in (1, 4, 512):
        x = torch.randn(m, hidden, device="cuda", dtype=torch.bfloat16)
        e = rel(mlp(x), ref_mlp(x))
        print(f"  shared-expert MLP M={m}: rel err {e:.4f}")
        assert e < MAX_REL_ERR, e
    assert mlp(torch.empty(0, hidden, device="cuda", dtype=torch.bfloat16)).shape == (0, hidden)

    for m in (1, 4):
        x = torch.randn(m, hidden, device="cuda", dtype=torch.bfloat16)
        st = torch.cuda.Stream()
        st.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(st):
            for _ in range(3):
                mlp(x)
        torch.cuda.current_stream().wait_stream(st)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            y = mlp(x)
        x.copy_(torch.randn_like(x))
        g.replay()
        torch.cuda.synchronize()
        assert torch.equal(y, mlp(x)), f"graph replay differs at M={m}"
    print("layers ok: load, forward, empty input, graph replay at M=1,4")


def check_serialized_resolution(model_dir):
    from sglang.srt.configs.model_config import ModelConfig
    from sglang.srt.server_args import ServerArgs

    src = Path(model_dir)
    tmp = Path(tempfile.mkdtemp())
    for p in src.iterdir():
        if p.suffix != ".safetensors" and p.name != "config.json":
            (tmp / p.name).symlink_to(p.resolve())
    cfg = json.loads((src / "config.json").read_text())
    cfg["quantization_config"].update(quant_method="int8ck_nvfp4", int8ck_serialized=True)
    (tmp / "config.json").write_text(json.dumps(cfg))
    mc = ModelConfig.from_server_args(ServerArgs(model_path=str(tmp), trust_remote_code=True))
    assert mc.quantization == "int8ck_nvfp4", mc.quantization
    print("serialized resolution ok: no flag ->", mc.quantization)


def check_script_targets(dense):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from make_dense_int8 import is_target

    targets = [n for n in dense.map if is_target(n)]
    # 30 GDN x (qkv, z, out) + 10 attention x (q, k, v, o, indexer) + 40 shared x 3 + 1 PLE x 2
    assert len(targets) == 262, len(targets)
    assert not [n for n in targets if not n.startswith(LM)], "target outside the language model"
    print("script targets ok: 262")


def check_serialized_loading(hf_quant, dense):
    from sglang.srt.layers.linear import MergedColumnParallelLinear, QKVParallelLinear
    from sglang.srt.layers.quantization.int8ck import Int8CkNvFp4Config, quantize_convrot_int8
    from sglang.srt.models.qwen3_5 import Qwen3_5GatedDeltaNet

    cfg = Int8CkNvFp4Config.from_config({**hf_quant, "int8ck_serialized": True})
    assert cfg.int8_serialized

    def load_shards(layer, shards):
        parts = [quantize_convrot_int8(w) for _, w in shards]
        for (shard_id, _), (q, s) in zip(shards, parts):
            layer.weight.weight_loader(layer.weight, q, shard_id)
            layer.weight_scale.weight_loader(layer.weight_scale, s, shard_id)
        layer.quant_method.process_weights_after_loading(layer)
        assert layer.weight.dtype == torch.int8
        assert torch.equal(layer.weight, torch.cat([q for q, _ in parts])), "int8 rows misplaced"
        assert torch.equal(layer.weight_scale, torch.cat([s for _, s in parts])), "scale rows misplaced"
        ref_q, ref_s = quantize_convrot_int8(torch.cat([w for _, w in shards]))
        flips = (layer.weight != ref_q).sum().item()
        rel = ((layer.weight_scale - ref_s).abs() / ref_s).max().item()
        assert flips <= layer.weight.numel() // 10**6 and rel < 1e-6, (flips, rel)
        return flips, rel

    gdn = f"{LM}.0.linear_attn"
    qkv, z = dense.get(f"{gdn}.in_proj_qkv.weight"), dense.get(f"{gdn}.in_proj_z.weight")
    with torch.device("cuda"):
        qkvz = MergedColumnParallelLinear(2048, [2048, 2048, 4096, 4096], bias=False, quant_config=cfg,
                                          prefix=f"{gdn}.in_proj_qkvz")
    Qwen3_5GatedDeltaNet._bind_packed_weight_loaders(qkvz)
    d_qkvz = load_shards(qkvz, [((0, 1, 2), qkv), (3, z)])

    attn = f"{LM}.3.self_attn"
    q, k, v = (dense.get(f"{attn}.{n}_proj.weight") for n in "qkv")
    with torch.device("cuda"):
        qkv_l = QKVParallelLinear(2048, 256, 32, 2, bias=False, quant_config=cfg, prefix=f"{attn}.qkv_proj")
    d_qkv = load_shards(qkv_l, [("q", q), ("k", k), ("v", v)])

    try:
        qkv_l.weight.weight_loader(qkv_l.weight, q, "q")
    except ValueError:
        pass
    else:
        raise AssertionError("bf16 into a serialized int8 param did not raise")
    print(f"serialized loading ok: rows placed exactly; vs load-time quantization (int8 flips, scale rel): "
          f"qkvz {d_qkvz}, qkv {d_qkv}; bf16 rejected")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--dense", default=DENSE)
    a = ap.parse_args()
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    torch.manual_seed(0)
    check_prefixes()
    cfg = check_resolution(a.model)
    dense = Dense(a.dense)
    check_real_weights(dense)
    init_parallel()
    check_layers(cfg, dense)
    hf_quant = json.loads((Path(a.model) / "config.json").read_text())["quantization_config"]
    check_serialized_resolution(a.model)
    check_script_targets(dense)
    check_serialized_loading(hf_quant, dense)
    print("ok")


if __name__ == "__main__":
    main()
