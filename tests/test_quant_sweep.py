"""scripts/quant_sweep.py pieces, without the model run (seconds, GPU).

- part_of agrees with make_parts.part_of on every tensor of the dense folder.
- nvfp4 fake quant of a real bf16 expert equals the stored NVFP4 expert (CPU), through nvfp4_dequant.
- nvfp4s (block scale search) stays in the NVFP4 grid, never loses to RTN per block, and
  quant_experts gives each expert its own global scale.
- nvfp4a: uniform channel weights == nvfp4s; weighted error never above nvfp4s's; ExpertStats
  sums equal a per-token loop on a small random experts module.
- int8ck: quant_int8ck equals sglang's quantize_convrot_int8; CkLinear runs and is close to bf16.
- ConvRot rotation: R @ R^-1 = I, `int8r` round trip is near lossless on rotated weights.
- Row-chunked quantization (CHUNK_ROWS, for lm_head) equals quantizing the whole tensor.
- Rule parsing and matching.

  .venv/bin/python tests/test_quant_sweep.py
"""

import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import quant_sweep as qs  # noqa: E402

DENSE = Path("data/Qwen4-35B-A3B-dense")


def rel(a, b):
    return ((a.float() - b.float()).norm() / b.float().norm()).item()


def check_parts():
    from make_parts import part_of
    names = json.loads((DENSE / qs.INDEX).read_text())["weight_map"]
    bad = [n for n in names if qs.part_of(n) != part_of(n)]
    assert not bad, bad[:5]
    counts = {}
    for n in names:
        counts[qs.sweep_part(n)] = counts.get(qs.sweep_part(n), 0) + 1
    assert counts["router"] == 40, counts
    print(f"parts ok: {len(names)} names agree with make_parts; {counts}")


def check_nvfp4():
    w = qs.Weights([qs.DENSE, qs.PLE_FP8, qs.MODEL])
    we = qs.Weights(qs.EXPERTS, qs.EXPERTS_INDEX)
    k = f"{qs.LM}layers.5.mlp.experts.down_proj"
    deq = qs.nvfp4_dequant(we.get(k)[:4], we.get(k + "_scale")[:4], we.get(k + "_scale_2")[:4], torch.float32)
    src = w.get(k)[:4]
    gpu = []
    for e in range(4):  # on the CPU, as analysis/quant_nvfp4.py ran: bit-identical
        fq = qs.fake_quant(src[e].float(), "nvfp4").to(qs.DEV)
        assert torch.equal(fq, deq[e]), (e, (fq - deq[e]).abs().max().item())
        s = src[e].to(qs.DEV)
        gpu.append(abs(rel(qs.fake_quant(s.float(), "nvfp4"), s) - rel(deq[e], s)))
    # On the GPU the global scale amax / 2688 can round 1 ulp apart; bf16 weights that sit exactly
    # on a rounding midpoint then go the other way. Same error, other codes.
    assert max(gpu) < 2e-3, gpu
    print(f"nvfp4 ok: fake quant == stored NVFP4 experts on CPU; on GPU the error differs by "
          f"{max(gpu):.1e} (quant rel err {rel(deq, src.to(qs.DEV)):.4f})")


def check_int8ck():
    from sglang.srt.layers.quantization.int8ck import quantize_convrot_int8
    w = qs.Weights([qs.DENSE, qs.PLE_FP8, qs.MODEL]).get(f"{qs.LM}layers.2.linear_attn.out_proj.weight").to(qs.DEV)
    q1, s1 = qs.quant_int8ck(w)
    q2, s2 = quantize_convrot_int8(w)
    assert torch.equal(q1, q2) and torch.equal(s1, s2)
    x = torch.randn(64, w.shape[1], device=qs.DEV, dtype=torch.bfloat16)
    ref = F.linear(x.float(), w.float())
    e = rel(qs.CkLinear(w)(x), ref)
    assert e < 0.03, e
    print(f"int8ck ok: same int8 and scales as sglang; CkLinear out rel err {e:.4f}")
    return w


def check_rotation(w):
    r, r_inv = qs.rotation(qs.DEV)
    assert torch.allclose(r @ r_inv, torch.eye(256, device=qs.DEV), atol=1e-4)
    from comfy_kitchen.backends.eager.quantization import rotate_int8_convrot_weight
    n, k = w.shape
    mine = (w.float().view(n, k // 256, 256) @ r).view(n, k)
    assert rel(mine, rotate_int8_convrot_weight(w.float(), 256)) < 1e-5
    errs = {f: rel(qs.fake_quant(w, f, (r, r_inv)), w) for f in ("int8", "int8r", "nvfp4", "nvfp4r",
                                                                   "int4g128", "int4g128r", "fp8")}
    assert errs["int8r"] < 0.02 and errs["nvfp4"] < 0.15, errs
    big = torch.randn(1000, 512, device=qs.DEV, dtype=torch.bfloat16) * torch.rand(1000, 1, device=qs.DEV)
    whole = {f: qs.fake_quant(big, f, (r, r_inv)) for f in ("nvfp4", "nvfp4r", "int4g128r", "fp8")}
    ck_whole = qs.CkLinear(big)
    qs.CHUNK_ROWS, saved = 96, qs.CHUNK_ROWS  # row chunks give the same result (global nvfp4 scale too)
    try:
        for f, y in whole.items():
            c = qs.fake_quant(big, f, (r, r_inv))
            if f.endswith("r"):  # the rotation matmul rounds by shape (~1 ulp): same error, a few codes moved
                assert abs(rel(c, big) - rel(y, big)) < 1e-3, f
            else:
                assert torch.equal(c, y), f
        ck = qs.CkLinear(big)
        assert (ck.q != ck_whole.q).float().mean() < 1e-3 and rel(ck.scale, ck_whole.scale) < 1e-5
    finally:
        qs.CHUNK_ROWS = saved
    print("rotation ok; chunked == whole; weight rel err " + " ".join(f"{f} {v:.4f}" for f, v in errs.items()))


def check_nvfp4s():
    w = qs.Weights([qs.DENSE, qs.PLE_FP8, qs.MODEL])
    src = w.get(f"{qs.LM}layers.5.mlp.experts.gate_up_proj")[:4].to(qs.DEV).float()  # fp32 out: exact grid values
    rtn, srch = qs.quant_experts(src, "nvfp4", None), qs.quant_experts(src, "nvfp4s", None)
    for e in range(4):  # every expert equals fake_quant alone on it (own global scale)
        assert torch.equal(rtn[e], qs.fake_quant(src[e], "nvfp4"))
    x, y = src.float().view(4, -1, 16), srch.float().view(4, -1, 16)
    r_ = rtn.float().view(4, -1, 16)
    assert ((y - x).pow(2).sum(-1) <= (r_ - x).pow(2).sum(-1) + 1e-12).all()
    s2 = src.float().abs().amax((1, 2)) / 2688  # NVFP4 grid: value / (s2 * e4m3 block scale) in E2M1
    bs = y.abs().amax(-1) / 6  # some code per block need not reach 6: check via a candidate scale
    grid = qs.E2M1.to(qs.DEV)
    ok = 0
    for f in (6, 4, 3, 2):  # largest code in the block is one of these (others rare)
        cand = (y.abs().amax(-1) / f / s2[:, None]).to(torch.float8_e4m3fn).float() * s2[:, None]
        q = y / cand[..., None].clamp_min(1e-30)
        fits = ((q.abs()[..., None] - grid).abs().amin(-1) < 1e-3).all(-1) | (cand == 0)
        ok = fits if f == 6 else ok | fits
    assert ok.float().mean() > 0.999, ok.float().mean()
    e_r, e_s = rel(rtn, src), rel(srch, src)
    assert e_s < e_r, (e_s, e_r)
    print(f"nvfp4s ok: rel err {e_r:.4f} (rtn) -> {e_s:.4f} (search); grid fit {ok.float().mean():.5f}")


def check_nvfp4a():
    w = qs.Weights([qs.DENSE, qs.PLE_FP8, qs.MODEL])
    src = w.get(f"{qs.LM}layers.5.mlp.experts.down_proj")[:4].to(qs.DEV).float()
    E, O, I = src.shape
    ones = torch.ones(E, I, device=qs.DEV)
    assert torch.equal(qs.quant_experts(src, "nvfp4a~x", None, ones), qs.quant_experts(src, "nvfp4s", None))
    cw = torch.rand(E, I, device=qs.DEV).pow(4) * 10 + 0.01  # strongly uneven channels
    a, b = qs.quant_experts(src, "nvfp4a~x", None, cw), qs.quant_experts(src, "nvfp4s", None)
    werr = lambda y: ((y - src).pow(2) * cw[:, None, :]).view(E, O, I // 16, 16).sum(-1)
    assert (werr(a) <= werr(b) + 1e-9).all()
    ra, rb = werr(a).sum().item(), werr(b).sum().item()
    assert ra < rb, (ra, rb)

    torch.manual_seed(0)  # ExpertStats vs a loop
    class M(nn.Module):
        def __init__(self):
            super().__init__()
            self.gate_up_proj = nn.Parameter(torch.randn(6, 8, 16, device=qs.DEV) * 0.3)
            self.down_proj = nn.Parameter(torch.randn(6, 16, 4, device=qs.DEV))
            self.act_fn = nn.SiLU()
    m, st = M(), qs.ExpertStats()
    st.src = "t"
    x = torch.randn(10, 16, device=qs.DEV)
    idx = torch.stack([torch.randperm(6, device=qs.DEV)[:2] for _ in range(10)])
    wts = torch.rand(10, 2, device=qs.DEV)
    st.hook(m, (x, idx, wts))
    gu, dn, n = torch.zeros(6, 16, device=qs.DEV), torch.zeros(6, 4, device=qs.DEV), torch.zeros(6, device=qs.DEV)
    for t in range(10):
        for k in range(2):
            e, r2 = idx[t, k].item(), wts[t, k].item() ** 2
            gu[e] += r2 * x[t] ** 2
            g, u = (m.gate_up_proj[e] @ x[t]).chunk(2)
            dn[e] += r2 * (m.act_fn(g) * u) ** 2
            n[e] += 1
    s_ = st.s["t"]
    assert torch.allclose(s_["gu"], gu, rtol=1e-4) and torch.allclose(s_["dn"], dn, rtol=1e-4, atol=1e-6) and torch.equal(s_["n"], n)
    cwts = st.weights("t")
    assert cwts["gate_up_proj"].shape == (6, 16) and cwts["down_proj"].shape == (6, 4)
    assert torch.allclose(cwts["gate_up_proj"].mean(-1), torch.ones(6, device=qs.DEV), atol=1e-5)
    print(f"nvfp4a ok: uniform == nvfp4s; weighted err {rb:.4g} -> {ra:.4g}; ExpertStats == loop")


def check_ngram_fp8():
    w = qs.Weights([qs.DENSE, qs.PLE_FP8, qs.MODEL])
    k = f"{qs.LM}layers.1.ple.ple_embedding.ngram_embedding.shard_"
    ng = qs.MemmapNgram(w, 1, fp8=True)
    assert ng.stored_fp8 and str(w.path(k + "0.weight")).startswith(str(qs.PLE_FP8))
    ids = torch.tensor([[0, 5, ng.rows - 1, ng.rows + 7, 3 * ng.rows + 11]])
    got = ng(ids)[0]
    for j, i in enumerate(ids[0].tolist()):
        ref = w.get(f"{k}{i // ng.rows}.weight")[i % ng.rows].to(torch.bfloat16).to(qs.DEV)
        assert torch.equal(got[j], ref), j
    assert len(w.map) >= 1256 + 128, len(w.map)
    print(f"ngram fp8 ok: memmap rows == stored fp8 table ({len(ng.parts)} shards x {ng.rows} rows); {len(w.map)} names")


def check_rules():
    pre = f"{qs.LM}layers.7."
    r = qs.Rule("proj_gdn@0-3,7:int4g128r")
    assert r.matches(pre + "linear_attn.in_proj_qkv.weight", 7)
    assert not r.matches(pre + "linear_attn.in_proj_a.weight", 7)  # layers_rest
    assert not r.matches(pre + "linear_attn.in_proj_qkv.weight", 5)
    assert qs.Rule("dense:int8ck").matches(pre + "mlp.shared_expert.up_proj.weight", 7)
    assert not qs.Rule("dense:int8ck").matches(pre + "mlp.gate.weight", 7)
    assert qs.Rule("router:fp8").matches(pre + "mlp.gate.weight", 7)
    assert qs.Rule(".o_proj:nvfp4").matches(f"{qs.LM}layers.3.self_attn.o_proj.weight", 3)
    assert qs.Rule("lm_head:int8ck").matches("lm_head.weight", None)
    assert qs.Rule("experts:nvfp4s").matches(pre + "mlp.experts.", 7)
    assert not qs.Rule("experts:nvfp4").matches(pre + "mlp.shared_expert.up_proj.weight", 7)
    assert not qs.Rule("experts@3:nvfp4").matches(pre + "mlp.experts.", 7)
    assert qs.Rule("experts:nvfp4a~translate").fmt == "nvfp4a~translate"
    assert not qs.Rule("lm_head@3:int8ck").matches("lm_head.weight", None)
    rules = [qs.Rule("dense:int8ck"), qs.Rule("proj_attn:bf16")]
    assert qs.fmt_for(rules, f"{qs.LM}layers.3.self_attn.q_proj.weight", 3) == "bf16"
    assert qs.fmt_for(rules, pre + "linear_attn.out_proj.weight", 7) == "int8ck"
    for bad in ("proj_gdn:int9", "proj_gdn", "proj_gdn:int8ckr"):
        try:
            qs.Rule(bad)
        except SystemExit:
            continue
        raise AssertionError(bad)
    print("rules ok")


if __name__ == "__main__":
    check_parts()
    check_nvfp4()
    check_nvfp4s()
    check_nvfp4a()
    check_ngram_fp8()
    w = check_int8ck()
    check_rotation(w)
    check_rules()
    print("ok")
