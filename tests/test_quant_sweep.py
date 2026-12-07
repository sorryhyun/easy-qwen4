"""scripts/quant_sweep.py pieces, without the model run (seconds, GPU).

- part_of agrees with make_parts.part_of on every tensor of the dense folder.
- nvfp4 fake quant of a real bf16 expert equals the stored NVFP4 expert (CPU), through nvfp4_dequant.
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
    w = qs.Weights(qs.MODEL)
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
    w = qs.Weights(qs.MODEL).get(f"{qs.LM}layers.2.linear_attn.out_proj.weight").to(qs.DEV)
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
    w = check_int8ck()
    check_rotation(w)
    check_rules()
    print("ok")
