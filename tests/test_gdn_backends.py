"""GDN kernels on sm_120: Triton (sglang fla) vs FlashInfer (CuTe-DSL) vs a torch fp32 recurrence.

Qwen4 linear-attn shapes: H=16 qk heads, HV=32 v heads, K=V=128, fp32 state pool.
Checks extend (chunked prefill, varlen, with initial state) and single-token decode,
output and final state, plus a rough timing. No server needed.

    .venv/bin/python tests/test_gdn_backends.py
"""

import os
import sys
import time
import traceback

import torch
import torch.nn.functional as F

os.environ.setdefault("FLASHINFER_DISABLE_VERSION_CHECK", "1")

from sglang.srt.layers.attention.linear.kernels.gdn_triton import TritonGDNKernel

H, HV, K, V = 16, 32, 128, 128
DEV = "cuda"
torch.manual_seed(0)


def ref_gdn(q, k, v, g, beta, state, scale):
    """q,k [T,H,K]; v [T,HV,V]; g,beta [T,HV]; state [HV,V,K] fp32. Returns o [T,HV,V], state."""
    q = F.normalize(q.float(), dim=-1, eps=1e-6) * scale
    k = F.normalize(k.float(), dim=-1, eps=1e-6)
    rep = HV // H
    q = q.repeat_interleave(rep, dim=1)
    k = k.repeat_interleave(rep, dim=1)
    S = state.clone()
    outs = []
    for t in range(q.shape[0]):
        S = S * g[t].float().exp()[:, None, None]
        kv = torch.einsum("hvk,hk->hv", S, k[t])
        u = (v[t].float() - kv) * beta[t].float()[:, None]
        S = S + u[:, :, None] * k[t][:, None, :]
        outs.append(torch.einsum("hvk,hk->hv", S, q[t]))
    return torch.stack(outs), S


def err(a, b):
    a, b = a.float(), b.float()
    return ((a - b).norm() / b.norm().clamp_min(1e-12)).item()


def make_kernels():
    ks = {"triton": TritonGDNKernel()}
    try:
        from sglang.srt.layers.attention.linear.kernels.gdn_flashinfer import (
            FlashInferGDNKernel,
        )

        ks["flashinfer"] = FlashInferGDNKernel()
    except Exception as e:
        print(f"flashinfer: construct failed: {type(e).__name__}: {e}")
    return ks


def bench(fn, n=20):
    fn()
    torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(n):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t) / n * 1e3


def test_extend(kernels, lens=(37, 300, 1024)):
    print(f"\n== extend, seq lens {lens}, fp32 state pool")
    T = sum(lens)
    N = len(lens)
    scale = K**-0.5
    q = torch.randn(1, T, H, K, device=DEV, dtype=torch.bfloat16)
    k = torch.randn(1, T, H, K, device=DEV, dtype=torch.bfloat16)
    v = torch.randn(1, T, HV, V, device=DEV, dtype=torch.bfloat16)
    g = F.logsigmoid(torch.randn(1, T, HV, device=DEV) + 3.0)  # decay ~0.95
    beta = torch.rand(1, T, HV, device=DEV).sigmoid()
    cu = torch.tensor([0, *torch.tensor(lens).cumsum(0).tolist()], device=DEV, dtype=torch.int32)
    pool0 = torch.randn(N + 3, HV, V, K, device=DEV) * 0.05
    idx = torch.tensor([2, 4, 1][:N], device=DEV, dtype=torch.int32)

    o_ref, s_ref = [], []
    for i in range(N):
        a, b = cu[i].item(), cu[i + 1].item()
        o, s = ref_gdn(q[0, a:b], k[0, a:b], v[0, a:b], g[0, a:b], beta[0, a:b], pool0[idx[i]], scale)
        o_ref.append(o)
        s_ref.append(s)
    o_ref = torch.cat(o_ref)

    for name, kern in kernels.items():
        try:
            pool = pool0.clone()
            res = kern.extend(q, k, v, g, beta,
                              ssm_states=pool, cache_indices=idx, query_start_loc=cu)
            o = res[0] if isinstance(res, tuple) else res
            o = o.reshape(T, HV, V)
            se = max(err(pool[idx[i]], s_ref[i]) for i in range(N))
            untouched = all(torch.equal(pool[j], pool0[j]) for j in range(N + 3) if j not in idx.tolist())

            def run():
                p = pool0.clone()
                kern.extend(q, k, v, g, beta, ssm_states=p, cache_indices=idx, query_start_loc=cu)

            ms = bench(run)
            print(f"{name:10s} out rel err {err(o, o_ref):.2e}  state rel err {se:.2e}  "
                  f"other slots untouched {untouched}  {ms:.2f} ms (incl. pool clone)")
        except Exception as e:
            print(f"{name:10s} FAILED: {type(e).__name__}: {str(e)[:300]}")
            traceback.print_exc(limit=3)


def test_decode(kernels, B=4):
    print(f"\n== decode, B={B}, fp32 state pool")
    scale = K**-0.5
    q = torch.randn(1, B, H, K, device=DEV, dtype=torch.bfloat16)
    k = torch.randn(1, B, H, K, device=DEV, dtype=torch.bfloat16)
    v = torch.randn(1, B, HV, V, device=DEV, dtype=torch.bfloat16)
    a = torch.randn(B, HV, device=DEV, dtype=torch.bfloat16)
    b = torch.randn(B, HV, device=DEV, dtype=torch.bfloat16)
    A_log = torch.log(torch.rand(HV, device=DEV) * 8 + 0.5)
    dt_bias = torch.randn(HV, device=DEV) * 0.5
    pool0 = torch.randn(B + 3, HV, V, K, device=DEV) * 0.05
    idx = torch.tensor([3, 1, 5, 2][:B], device=DEV, dtype=torch.int32)
    cu = torch.arange(B + 1, device=DEV, dtype=torch.int32)

    gg = -A_log.exp() * F.softplus(a.float() + dt_bias)
    bb = b.float().sigmoid()
    o_ref, s_ref = [], []
    for i in range(B):
        o, s = ref_gdn(q[0, i:i + 1], k[0, i:i + 1], v[0, i:i + 1], gg[i:i + 1], bb[i:i + 1], pool0[idx[i]], scale)
        o_ref.append(o[0])
        s_ref.append(s)
    o_ref = torch.stack(o_ref)

    for name, kern in kernels.items():
        try:
            pool = pool0.clone()
            o = kern.decode(q, k, v, a, b, A_log=A_log, dt_bias=dt_bias, ssm_states=pool,
                            cache_indices=idx, query_start_loc=cu)
            o = o.reshape(B, HV, V)
            se = max(err(pool[idx[i]], s_ref[i]) for i in range(B))

            def run():
                kern.decode(q, k, v, a, b, A_log=A_log, dt_bias=dt_bias, ssm_states=pool,
                            cache_indices=idx, query_start_loc=cu)

            ms = bench(run, 50)
            print(f"{name:10s} out rel err {err(o, o_ref):.2e}  state rel err {se:.2e}  {ms * 1e3:.1f} us/call (eager)")
        except Exception as e:
            print(f"{name:10s} FAILED: {type(e).__name__}: {str(e)[:300]}")
            traceback.print_exc(limit=3)


if __name__ == "__main__":
    print(torch.cuda.get_device_name(), torch.cuda.get_device_capability())
    ks = make_kernels()
    print("kernels:", list(ks))
    test_extend(ks)
    test_decode(ks)
