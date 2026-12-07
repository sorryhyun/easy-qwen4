"""Unit test, no server: int8 hyper-connection mix weights (SGLANG_QWEN4_HC_MIX_INT8).

sglang-src layers/hyperconnection.py ``HyperConnectionConfig(mix_int8=True)`` builds
``input_mix_weight_down/up`` as int8 with an fp32 scale per output row (never a bf16 weight on the
device), quantized by the weight's loader from the bf16 checkpoint tensor; kernels/ops/gemm/hc_mix.py
``fused_hc_mix`` dequantizes them in the persistent kernel (rows <= 16), other row counts take the
torch.compile path on bf16 dequantized weights. On a real layer's weights:

1. weight bytes halve and no bf16 mix weight is allocated; weight rel err of the per-row int8;
2. fused int8 output vs an fp32 reference on the dequantized weights (kernel error only, at the
   bf16 fused kernel's level) and vs the bf16 weights (quantization error), rows 1..16 and 64;
3. CUDA graph capture/replay of the int8 fused path equals eager;
4. time of the bf16 and int8 fused kernels, 81 mixes per step (one decode token) in a graph.

  .venv/bin/python tests/test_hc_mix_int8.py [--dense DIR] [--layer N]
"""

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open

DENSE = "data/Qwen4-35B-A3B-dense"
INDEX = "model.safetensors.index.json"
HC, HS, LOWRANK = 4, 2048, 256


def tensor(folder, name):
    f = json.loads((Path(folder) / INDEX).read_text())["weight_map"][name]
    with safe_open(Path(folder) / f, "pt") as sf:
        return sf.get_tensor(name)


def reference(x, w_down, w_up):
    """GatedResidual._mix_compute in fp32."""
    x, w_down, w_up = x.float(), w_down.float(), w_up.float()
    t = F.silu(x @ w_down.T / HC)
    gate = torch.sigmoid(t @ w_up.T).unflatten(-1, (HC, HS))
    return (gate * x.unflatten(-1, (HC, HS))).mean(dim=-2)


def rel(a, b):
    return ((a.float() - b.float()).norm() / b.float().norm()).item()


def make_mix(down, up, int8):
    """Built under the device context, as the model is; weights go through their loaders."""
    from sglang.srt.layers.hyperconnection import GatedResidual, HyperConnectionConfig
    from sglang.srt.model_loader.weight_utils import default_weight_loader

    cfg = HyperConnectionConfig(
        hc_count=HC, hidden_size=HS, params_dtype=torch.bfloat16, hc_lowrank=LOWRANK,
        rms_norm_eps=1e-6, hc_per_branch_norm=True, mix_int8=int8,
    )
    torch.cuda.synchronize()
    base = torch.cuda.memory_allocated()
    with torch.device("cuda"):
        mix = GatedResidual(cfg, use_mix=True, use_combine=False)
    built = torch.cuda.memory_allocated() - base
    for lin, w in ((mix.input_mix_weight_down, down), (mix.input_mix_weight_up, up)):
        loader = getattr(lin.weight, "weight_loader", default_weight_loader)
        loader(lin.weight, w.cpu())
    return mix, built


def run_mix(mix, x):
    return mix.mix(x, normalized_input=x)[0]


def graph_time(fn, reps=81, iters=50):
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            fn()
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(reps):
            out = fn()
    g.replay()
    torch.cuda.synchronize()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        g.replay()
    end.record()
    torch.cuda.synchronize()
    return g, out, start.elapsed_time(end) / iters


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dense", default=DENSE)
    ap.add_argument("--layer", type=int, default=10)
    a = ap.parse_args()
    torch.manual_seed(0)
    prefix = f"model.language_model.layers.{a.layer}.attn_hyper_connection.input_mix_weight_"
    down = tensor(a.dense, prefix + "down.weight").cuda()
    up = tensor(a.dense, prefix + "up.weight").cuda()
    assert down.shape == (LOWRANK, HC * HS) and up.shape == (HC * HS, LOWRANK), (down.shape, up.shape)

    bf16, before = make_mix(down, up, int8=False)
    q, after = make_mix(down, up, int8=True)
    wd = q.input_mix_weight_down
    wu = q.input_mix_weight_up
    assert wd.weight.dtype == torch.int8 and wu.weight.dtype == torch.int8
    deq_down, deq_up = (lin.weight.float() * lin.weight_scale[:, None] for lin in (wd, wu))
    print(f"1. bytes {before / 2**20:.2f} -> {after / 2**20:.2f} MiB; "
          f"weight rel err down {rel(deq_down, down):.4f} up {rel(deq_up, up):.4f}")
    assert after < 0.52 * before

    from sglang.kernels.ops.gemm.hc_mix import fused_hc_mix_supported

    print("2. rows  bf16-fused/ref  int8/ref(deq)  int8/ref(bf16)")
    for rows in (1, 2, 4, 8, 16, 64):
        x = torch.randn(rows, HC * HS, device="cuda", dtype=torch.bfloat16)
        fused = fused_hc_mix_supported(x, wd.weight, wu.weight, w_int8=True)
        assert fused == (rows <= 16), rows
        ref_bf16 = reference(x, down, up)
        ref_deq = reference(x, deq_down, deq_up)
        e_bf16 = rel(run_mix(bf16, x), ref_bf16)
        e_kern = rel(run_mix(q, x), ref_deq)
        e_q = rel(run_mix(q, x), ref_bf16)
        print(f"   {rows:4d}  {e_bf16:.5f}        {e_kern:.5f}        {e_q:.5f}"
              f"{'' if fused else '  (torch.compile path)'}")
        assert e_kern < 2 * e_bf16 + 1e-3, (rows, e_kern, e_bf16)
        assert e_q < 0.02, (rows, e_q)

    x = torch.randn(1, HC * HS, device="cuda", dtype=torch.bfloat16)
    eager = run_mix(q, x)
    g, out, _ = graph_time(lambda: run_mix(q, x), reps=1, iters=1)
    x.copy_(torch.randn_like(x))
    g.replay()
    torch.cuda.synchronize()
    replay_err = rel(out, run_mix(q, x))
    print(f"3. graph replay vs eager on new input: rel {replay_err:.2e}")
    assert replay_err < 1e-2 and rel(eager, out) > 0  # replay saw the new input

    for rows in (1, 4):
        x = torch.randn(rows, HC * HS, device="cuda", dtype=torch.bfloat16)
        _, _, t_bf16 = graph_time(lambda: run_mix(bf16, x))
        _, _, t_q = graph_time(lambda: run_mix(q, x))
        print(f"4. rows {rows}: 81 mixes bf16 {t_bf16:.3f} ms, int8 {t_q:.3f} ms")
    print("OK")


if __name__ == "__main__":
    main()
