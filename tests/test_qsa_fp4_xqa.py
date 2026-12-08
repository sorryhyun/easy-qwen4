"""Unit test, no server: QSA sparse decode on the NVFP4 KV directly (FlashInfer xqa, sm_120).

questions.md item 2. sglang's native fp4 decode (`_forward_trtllm_sparse`, `native_fp4`) is gated to
SM100: it feeds trtllm-gen fp8 Q, fp8 output and V scales in trtllm-gen's 4-token interleave. On
sm_120 `trtllm_batch_decode_with_kv_cache(backend="auto")` goes to xqa, which takes bf16/fp16 Q
only, and fp8 output only with an fp8 KV. The one shape xqa can run here: bf16 Q, NVFP4 KV (uint8
codes + e4m3 block scales), bf16 output. On QSA's decode shape (16 Q / 2 KV heads, head_dim 256,
page 64, the packed top-k rows), with random pool values quantized to NVFP4 as the pool stores them:

1. which scale layout xqa reads (linear, or the V interleave sglang writes for trtllm-gen);
2. NVFP4 xqa vs an fp32 reference on the dequantized KV, next to today's path (KV dequantized to a
   bf16 scratch, bf16 xqa) vs the same reference;
3. time of both decode calls (attention only; the gather is separate), and of the two gathers'
   bytes written.

  .venv/bin/python tests/test_qsa_fp4_xqa.py
"""

import torch
from flashinfer.decode import trtllm_batch_decode_with_kv_cache

from sglang.kernels.ops.quantization.fp4_compressed_kv import (
    dequantize_compressed_kv_fp4,
)

QH, KVH, D, PAGE = 16, 2, 256, 64
E2M1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])


def quant_nvfp4(x):
    """x [..., D] fp32 -> (codes uint8 [..., D/2], scales uint8 [..., D/16]); low nibble first."""
    blocks = x.view(*x.shape[:-1], D // 16, 16)
    amax = blocks.abs().amax(-1, keepdim=True).clamp_min(1e-6)
    scale = (amax / 6.0).to(torch.float8_e4m3fn)
    s = scale.float().clamp_min(1e-12)
    mag = (blocks.abs() / s).clamp(max=6.0)
    table = E2M1.to(x.device)
    idx = (mag.unsqueeze(-1) - table).abs().argmin(-1)
    nib = (idx | ((blocks < 0) & (idx > 0)).long() << 3).view(*x.shape[:-1], D).to(torch.uint8)
    codes = nib[..., 0::2] | (nib[..., 1::2] << 4)
    return codes.contiguous(), scale.view(torch.uint8).squeeze(-1).contiguous()


def interleave4(sf):
    """sglang's V-scale write for trtllm-gen: within each group of 4 tokens, block b of token t goes
    to position b*4 + t (per page, per head). sf [pages, H, page, D/16]."""
    p, h, n, nb = sf.shape
    return sf.view(p, h, n // 4, 4, nb).transpose(-1, -2).reshape(p, h, n, nb).contiguous()


def reference(q, k, v, counts, stride):
    """q [B, QH, D]; k/v [B*stride, KVH, D] fp32 (NHD rows); attention over the first counts[b] rows."""
    out = torch.empty(q.shape, dtype=torch.float32, device=q.device)
    g = QH // KVH
    for b in range(q.shape[0]):
        n = int(counts[b])
        kb = k[b * stride : b * stride + n].transpose(0, 1)  # [KVH, n, D]
        vb = v[b * stride : b * stride + n].transpose(0, 1)
        qb = q[b].float().view(KVH, g, D)
        att = torch.softmax(qb @ kb.transpose(-1, -2) * D**-0.5, -1)
        out[b] = (att @ vb).reshape(QH, D)
    return out


def run(query, kc, vc, sf, tables, counts, stride, ws):
    return trtllm_batch_decode_with_kv_cache(
        query=query,
        kv_cache=(kc, vc),
        workspace_buffer=ws,
        block_tables=tables,
        seq_lens=counts,
        max_seq_len=stride,
        bmm1_scale=D**-0.5,
        bmm2_scale=1.0,
        kv_cache_sf=sf,
    )


def rel(a, b):
    return ((a.float() - b).norm() / b.norm()).item()


def time_call(fn, iters=200):
    g = torch.cuda.CUDAGraph()
    fn()
    torch.cuda.synchronize()
    with torch.cuda.graph(g):
        for _ in range(10):
            fn()
    g.replay()
    torch.cuda.synchronize()
    t0, t1 = torch.cuda.Event(True), torch.cuda.Event(True)
    t0.record()
    for _ in range(iters // 10):
        g.replay()
    t1.record()
    torch.cuda.synchronize()
    return t0.elapsed_time(t1) / iters * 1000  # us


def main():
    torch.manual_seed(0)
    dev = "cuda"
    cap = torch.cuda.get_device_capability()
    print(f"device sm_{cap[0]}{cap[1]}")
    ws = torch.zeros(32 * 1024 * 1024, dtype=torch.uint8, device=dev)
    ok = True
    for batch, stride in ((1, 2048), (4, 2048), (1, 8192)):
        pages_per_row = stride // PAGE
        rows = batch * stride
        # pool-like K/V with an outlier channel, quantized as the pool stores them
        torch.cuda.empty_cache()
        k = torch.randn(rows, KVH, D, device=dev)
        k[..., 7] *= 8
        kq, ks = quant_nvfp4(k)
        del k
        vq, vs = quant_nvfp4(torch.randn(rows, KVH, D, device=dev))
        kd = dequantize_compressed_kv_fp4(kq, ks, torch.float32)
        vd = dequantize_compressed_kv_fp4(vq, vs, torch.float32)
        counts = torch.randint(stride // 2, stride + 1, (batch,), device=dev, dtype=torch.int32)
        counts[0] = stride
        tables = torch.arange(batch * pages_per_row, device=dev, dtype=torch.int32).view(batch, -1)
        q = (torch.randn(batch, QH, D, device=dev) * 2).to(torch.bfloat16)
        ref = reference(q, kd, vd, counts, stride)

        def hnd(x):  # [rows, KVH, X] -> [pages, KVH, PAGE, X]
            return x.view(-1, PAGE, KVH, x.shape[-1]).permute(0, 2, 1, 3).contiguous()

        # today: bf16 scratch
        kb, vb = hnd(kd.to(torch.bfloat16)), hnd(vd.to(torch.bfloat16))
        out_bf16 = run(q, kb, vb, None, tables, counts, stride, ws)
        # native NVFP4
        kc, vc = hnd(kq), hnd(vq)
        ksf, vsf = hnd(ks), hnd(vs)
        layouts = {
            "linear": (ksf, vsf),
            "v-interleave": (ksf, interleave4(vsf)),
        }
        errs = {}
        for name, (a, b) in layouts.items():
            sf = (a.view(torch.float8_e4m3fn), b.view(torch.float8_e4m3fn))
            try:
                out = run(q, kc, vc, sf, tables, counts, stride, ws)
                errs[name] = rel(out, ref)
            except Exception as e:  # noqa: BLE001
                errs[name] = f"{type(e).__name__}: {str(e).splitlines()[0][:120]}"
        e_bf16 = rel(out_bf16, ref)
        print(f"\nbatch {batch} stride {stride} counts {counts.tolist()}")
        print(f"  bf16 scratch xqa   rel err vs fp32 ref {e_bf16:.2e}")
        for name, e in errs.items():
            print(f"  nvfp4 xqa {name:13s}" + (f"rel err {e:.2e}" if isinstance(e, float) else e))
        lin = errs["linear"]
        if not (isinstance(lin, float) and lin < 3 * e_bf16 + 1e-3):
            ok = False
        else:
            sf = (ksf.view(torch.float8_e4m3fn), vsf.view(torch.float8_e4m3fn))
            t_bf16 = time_call(lambda: run(q, kb, vb, None, tables, counts, stride, ws))
            t_fp4 = time_call(lambda: run(q, kc, vc, sf, tables, counts, stride, ws))
            per_layer_bf16 = 2 * rows * KVH * D * 2
            per_layer_fp4 = 2 * rows * KVH * (D // 2 + D // 16)
            print(
                f"  decode call: bf16 {t_bf16:.1f} us, nvfp4 {t_fp4:.1f} us; "
                f"scratch written per layer {per_layer_bf16 / 1e6:.2f} MB -> {per_layer_fp4 / 1e6:.2f} MB"
            )
    print("\nPASS" if ok else "\nFAIL: nvfp4 xqa (linear scales) does not match the reference")


if __name__ == "__main__":
    main()
