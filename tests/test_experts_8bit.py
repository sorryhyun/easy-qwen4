"""Unit test, no server: 8-bit routed experts (`int8ck_experts: fp8 | int8`, scripts/make_experts_8bit.py).

On the first E experts of a real layer (bf16 source shards):

1. weight rel err of the per-row fp8 / int8 quantization;
2. the config resolves FusedMoE to the triton W8A8 method, and its weight loader takes the fused
   checkpoint tensors (gate_up split in two as qwen4_exp.py does) to exactly the quantized rows;
3. the triton W8A8 MoE vs an fp32 reference: on the dequantized weights (kernel + activation
   quantization error) and on the bf16 weights (total), next to the bf16 triton MoE's own error;
4. CUDA graph capture/replay equals eager;
5. time of one layer's MoE at bs 1 / 2 (top-8 of E resident experts) in a graph, bf16 vs 8-bit.

  .venv/bin/python tests/test_experts_8bit.py [--layer N] [--experts E]
"""

import argparse
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
from make_experts_8bit import dequantize, quantize  # noqa: E402

SRC = Path("data/Qwen4-35B-A3B")
TOP_K = 8


def expert_tensor(layer, which, n):
    name = f"model.language_model.layers.{layer}.mlp.experts.{which}"
    f = json.loads((SRC / "model.safetensors.index.json").read_text())["weight_map"][name]
    with safe_open(SRC / f, "pt") as sf:
        return sf.get_slice(name)[:n]


def init_parallel():
    from sglang.srt.distributed import init_distributed_environment, initialize_model_parallel
    from sglang.srt.distributed.parallel_state import monkey_patch_vllm_parallel_state
    from sglang.test.test_utils import publish_build_topology

    init_distributed_environment(backend="nccl", world_size=1, rank=0, local_rank=0,
                                 distributed_init_method="tcp://127.0.0.1:29657")
    publish_build_topology(tp_size=1)
    initialize_model_parallel()
    monkey_patch_vllm_parallel_state()


def rel(a, b):
    return ((a.float() - b.float()).norm() / b.float().norm()).item()


def reference(x, w13, w2, ids, wts):
    """fp32 MoE: silu(gate) * up, router weight on the output, top-k sum."""
    x = x.float()
    out = torch.zeros_like(x)
    for k in range(ids.shape[1]):
        e = ids[:, k]
        h = torch.bmm(w13[e].float(), x.unsqueeze(-1)).squeeze(-1)
        gate, up = h.chunk(2, dim=-1)
        a = F.silu(gate) * up
        y = torch.bmm(w2[e].float(), a.unsqueeze(-1)).squeeze(-1)
        out += wts[:, k : k + 1] * y
    return out


def check_loader(fmt, w13_bf16, w2_bf16, q13, s13, q2, s2):
    """FusedMoE built with the int8ck config gets the W8A8 method; the fused tensors load as
    qwen4_exp.load_weights feeds them (gate_up chunked on dim -2, one expert at a time)."""
    from sglang.srt.layers.moe.fused_moe_triton.layer import FusedMoE
    from sglang.srt.layers.quantization.int8ck import Int8CkNvFp4Config

    E, two_i, H = w13_bf16.shape
    cfg = Int8CkNvFp4Config.from_config({
        "quant_method": "int8ck_nvfp4", "quant_algo": "W4A16_NVFP4", "group_size": 16,
        "ignore": ["*proj*", "lm_head", "visual*", "*shared_expert*", "mtp*"],
        "int8ck_serialized": True, "int8ck_experts": fmt,
    })
    with torch.device("cuda"):
        moe = FusedMoE(num_experts=E, top_k=TOP_K, hidden_size=H, intermediate_size=two_i // 2,
                       layer_id=0, params_dtype=torch.bfloat16, quant_config=cfg,
                       prefix="model.layers.0.mlp.experts")
    method = type(moe.quant_method).__name__
    want = "W8A8FP8MoEMethod" if fmt == "fp8" else "W8A8Int8MoEMethod"
    assert method == want, method
    params = dict(moe.named_parameters())
    for ck_suffix, param_name, tensors in (("", "w13_weight", q13), ("_scale", "w13_weight_scale", s13)):
        gate, up = tensors.chunk(2, dim=-2)
        p = params[param_name]
        for shard, part in (("w1", gate), ("w3", up)):
            for e in range(E):
                p.weight_loader(p, part[e], param_name, shard, e)
    for param_name, tensors in (("w2_weight", q2), ("w2_weight_scale", s2)):
        p = params[param_name]
        for e in range(E):
            p.weight_loader(p, tensors[e], param_name, "w2", e)
    moe.quant_method.process_weights_after_loading(moe)
    for name, want_t in (("w13_weight", q13), ("w13_weight_scale", s13), ("w2_weight", q2), ("w2_weight_scale", s2)):
        got = getattr(moe, name).data
        assert got.dtype == want_t.dtype and torch.equal(got.cpu().view(torch.uint8) if got.element_size() == 1 else got.cpu(),
                                                         want_t.view(torch.uint8) if want_t.element_size() == 1 else want_t), name
    print(f"  loader: {method}, fused gate_up/down + per-row scales load exactly")


def run_moe(x, w13, w2, ids, wts, fmt, s13=None, s2=None):
    from sglang.srt.layers.moe.moe_runner.base import MoeRunnerConfig
    from sglang.srt.layers.moe.moe_runner.triton_utils.fused_moe import fused_experts
    from sglang.srt.layers.moe.topk import StandardTopKOutput

    E = w13.shape[0]
    rc = MoeRunnerConfig(num_experts=E, num_local_experts=E, top_k=TOP_K, inplace=False)
    return fused_experts(
        x, w13, w2, StandardTopKOutput(wts, ids, None), rc,
        use_fp8_w8a8=fmt == "fp8", use_int8_w8a8=fmt == "int8",
        per_channel_quant=fmt is not None, w1_scale=s13, w2_scale=s2,
    )


def graph(fn):
    st = torch.cuda.Stream()
    st.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(st):
        for _ in range(3):
            fn()
    torch.cuda.current_stream().wait_stream(st)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        y = fn()
    return g, y


def time_graph(g, iters=200):
    for _ in range(10):
        g.replay()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        g.replay()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / iters * 1000  # us


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layer", type=int, default=5)
    ap.add_argument("--experts", type=int, default=64)
    args = ap.parse_args()
    torch.manual_seed(0)
    init_parallel()

    E = args.experts
    w13 = expert_tensor(args.layer, "gate_up_proj", E).cuda()  # [E, 2I, H]
    w2 = expert_tensor(args.layer, "down_proj", E).cuda()  # [E, H, I]
    H = w13.shape[-1]
    print(f"layer {args.layer}: {E} experts, w13 {tuple(w13.shape)}, w2 {tuple(w2.shape)}")

    # Hidden states at the scale of a real MoE input: rms-normed, so ~unit rows.
    xs = {m: torch.randn(m, H, device="cuda", dtype=torch.bfloat16) for m in (1, 2, 16, 256)}
    routes = {}
    for m in xs:
        logits = torch.randn(m, E, device="cuda")
        wts, ids = torch.topk(logits.softmax(-1), TOP_K, dim=-1)
        routes[m] = (ids.to(torch.int32), (wts / wts.sum(-1, keepdim=True)).float())

    bf16_err = {}
    for m, x in xs.items():
        ids, wts = routes[m]
        bf16_err[m] = rel(run_moe(x, w13, w2, ids, wts, None), reference(x, w13, w2, ids, wts))
    print("  bf16 triton vs fp32 ref: " + " ".join(f"m{m} {e:.4f}" for m, e in bf16_err.items()))

    gb, _ = graph(lambda: run_moe(xs[1], w13, w2, *routes[1], None))
    t_bf16 = time_graph(gb)

    ok = True
    for fmt in ("fp8", "int8"):
        print(f"[{fmt}]")
        q13, s13 = quantize(w13, fmt)
        q2, s2 = quantize(w2, fmt)
        print(f"  weight rel err: gate_up {rel(dequantize(q13, s13), w13):.4f}  down {rel(dequantize(q2, s2), w2):.4f}")
        check_loader(fmt, w13, w2, q13.cpu(), s13.cpu(), q2.cpu(), s2.cpu())
        d13, d2 = dequantize(q13, s13), dequantize(q2, s2)
        for m, x in xs.items():
            ids, wts = routes[m]
            y = run_moe(x, q13, q2, ids, wts, fmt, s13, s2)
            kern, total = rel(y, reference(x, d13, d2, ids, wts)), rel(y, reference(x, w13, w2, ids, wts))
            print(f"  m{m}: vs ref on dequantized {kern:.4f}  vs ref on bf16 {total:.4f}")
            ok &= kern < 0.08 and total < 0.1
        for m in (1, 2):
            fn = lambda m=m: run_moe(xs[m], q13, q2, *routes[m], fmt, s13, s2)  # noqa: E731
            g, y = graph(fn)
            g.replay()
            torch.cuda.synchronize()
            same = torch.equal(y, fn())
            ok &= same
            if m == 1:
                t = time_graph(g)
                print(f"  graph replay == eager (m1): {same}; one layer bs 1: bf16 {t_bf16:.1f} us, {fmt} {t:.1f} us")
            else:
                print(f"  graph replay == eager (m2): {same}")
    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
