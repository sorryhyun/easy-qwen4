"""Per-part quantization loss of the dense weights, on the GPU, without the server.

The text model runs layer-major with transformers' Qwen4 modules (as upstream analysis/route.py
does on the CPU): one decoder layer at a time is read from disk, every sample of every config goes
through it, then it is dropped. Each config quantizes some parts and keeps its own residual stream,
so one disk pass scores them all against `base` (bf16 dense, the same background).

Background, same in every config (as in serving by default): routed experts dequantized from the
NVFP4 folder (`--experts bf16` reads the original bf16), the PLE n-gram table cast to fp8 e4m3
(`--ple-table bf16` keeps it), attention in bf16 (no KV quantization). Samples are the text tasks
of analysis/out/*.npz (translate, tag2nl: token ids and roles), teacher-forced.

Config: `--cfg NAME=RULE[+RULE...]`, RULE = `PART[@LAYERS]:FMT`.
  PART: proj_gdn, proj_attn, proj_shared_expert, proj_ple (make_parts.py's int8 targets),
        dense (those four), router, layers_rest (the rest: in_proj_a/b, shared_expert_gate,
        hyper-connection linears incl. the final mixer), lm_head, or any substring of a checkpoint name (`.o_proj`, `in_proj_z`, `index_qk`).
  LAYERS: `0-9`, `3,7,11`; omitted = every layer.
  FMT: bf16; int8ck (W8A8 ConvRot through comfy_kitchen.int8_linear, the serving kernel);
       weight-only fake quant: int8 / fp8 (per-row scale), nvfp4 (16-block e4m3 scale + global),
       int{2..8}g{N} (symmetric, per N-column group), each with an `r` suffix for the same
       ConvRot rotation as int8ck applied before quantizing (nvfp4r, int4g128r);
       jit (not a quantization: w * (1 + 2^-8 N(0,1)), about 1 bf16 ulp) for the noise floor.
       nvfp4s: nvfp4 with a per-block scale search (the e4m3 block scale of amax/6 times each of
       NVFP4_SEARCH, the one with the least squared error; same format, data-free).
       nvfp4a~SRC (experts only): nvfp4s with the block error weighted per input channel by
       E[r^2 x^2] of that expert's routed inputs on the base (bf16) stream, r the routing weight
       (gate_up: the layer's hidden state; down: act(gate) * up). SRC: a task of the samples
       (translate, tag2nl: in-sample for that task, held out for the other), `calib` (--calib-npz /
       --calib-text, never scored) or `all` (every sample and calib). An expert with n routed tokens
       mixes its own statistic with the layer's all-expert mean as n / (n + CALIB_PRIOR).
  PART `experts`: the routed experts ([E, out, in], one nvfp4 global scale per expert, as
       analysis/quant_nvfp4.py); needs `--experts bf16`, and only `experts` rules apply to them.
`--each FMT[,FMT]` adds one config per part (and `dense`) for each format.

Output (--out JSON, also printed):
  configs: per task answer NLL and its change vs base, KL(base || cfg), top-1 accuracy and
           agreement with base's argmax, router top-8 overlap with base (per layer and mean),
           residual-stream drift ||h - h_base|| / ||h_base|| per layer.
  local:   per module and layer, output rel err of each --local-fmts format on the base stream's
           real inputs (one layer at a time, no propagation), and weight rel err.

  .venv/bin/python scripts/quant_sweep.py --each int8ck,nvfp4 --out runs/sweep-int8ck-nvfp4.json
  .venv/bin/python scripts/quant_sweep.py --cfg 'gdn4=proj_gdn:int4g128r' --cfg 'all8=dense:int8ck+lm_head:int8ck'
  smoke: --limit 1 --layers 2 (no logits: drift, router and local only); --layers 2 --head runs
  the head stage on every sample, to check its memory without the 40-layer run
"""

from __future__ import annotations

import argparse
import json
import re
import struct
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open
from torch import nn

MODEL = Path("data/Qwen4-35B-A3B")  # config, samples; bf16 experts (only its expert shards are kept)
DENSE = Path("data/Qwen4-35B-A3B-dense")  # every tensor but the experts and n-gram table, bf16
PLE_FP8 = Path("data/Qwen4-35B-A3B-PLE-fp8")  # n-gram table, fp8 e4m3 (make_ple.py)
EXPERTS = Path("data/Qwen4-35B-A3B-NVFP4-experts")
EXPERTS_INDEX = "experts.safetensors.index.json"
REF = MODEL / "analysis/out"
INDEX = "model.safetensors.index.json"
LM = "model.language_model."
DEV = "cuda"

# ---------------------------------------------------------------- parts (= make_parts.part_of, without sglang)

CONVROT_GROUP = 256
MERGED = {"q_proj": "qkv_proj", "k_proj": "qkv_proj", "v_proj": "qkv_proj",
          "gate_proj": "gate_up_proj", "up_proj": "gate_up_proj",
          "in_proj_qkv": "in_proj_qkvz", "in_proj_z": "in_proj_qkvz"}
INT8_TARGET_RE = re.compile(  # sglang-src int8ck.py _INT8_TARGET_RE
    r"\.(?:linear_attn\.(?:in_proj_qkvz|out_proj)|self_attn\.(?:qkv_proj|o_proj)|index_qk_proj"
    r"|shared_expert\.(?:gate_up_proj|down_proj)|ple\.(?:key_proj|value_proj))$")
PROJ_GROUPS = (("linear_attn.", "proj_gdn"), ("self_attn.", "proj_attn"),
               ("mlp.shared_expert.", "proj_shared_expert"), (".ple.", "proj_ple"))
PARTS = ("proj_gdn", "proj_attn", "proj_shared_expert", "proj_ple", "layers_rest", "router", "lm_head")
ROUTER = "mlp.gate"  # Qwen4MoeTextTopKRouter: a bare weight, not an nn.Linear


def is_target(name: str) -> bool:
    if not name.endswith(".weight") or "visual" in name or "mtp" in name:
        return False
    p = name.removesuffix(".weight").split(".")
    p[-1] = MERGED.get(p[-1], p[-1])
    return INT8_TARGET_RE.search(".".join(p)) is not None


def part_of(name: str) -> str:
    if name == "lm_head.weight":
        return "lm_head"
    if name == LM + "embed_tokens.weight":
        return "embed_tokens"
    if name.startswith("model.visual."):
        return "vision"
    if name.startswith("mtp."):
        return "mtp"
    if is_target(name):
        return next(part for key, part in PROJ_GROUPS if key in name)
    return "layers_rest"


def sweep_part(name: str) -> str:
    """part_of, with the router split out of layers_rest."""
    part = part_of(name)
    return "router" if part == "layers_rest" and name.endswith(f".{ROUTER}.weight") else part


# ---------------------------------------------------------------- formats

E2M1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
FMT_RE = re.compile(r"^(?:bf16|jit|int8ck|int8|fp8|nvfp4s?|int[2-8]g\d+)r?$")
NVFP4_SEARCH = (1.0, 0.95, 0.9, 0.85, 0.8, 0.75, 1.05, 1.1)  # nvfp4s block-scale factors
ACT_FMT_RE = re.compile(r"^nvfp4a~(\w+)$")
CALIB_PRIOR = 32  # routed tokens at which an expert's own channel statistic gets half the weight
JIT = 2.0 ** -8  # `jit`: w * (1 + JIT * N(0, 1)), about 1 bf16 ulp: the noise floor of every metric


def check_fmt(fmt: str) -> str:
    if ACT_FMT_RE.match(fmt):
        return fmt
    if not FMT_RE.match(fmt) or fmt in ("bf16r", "int8ckr", "jitr"):
        raise SystemExit(f"unknown format {fmt!r}")
    return fmt


def rotation(dev) -> tuple[torch.Tensor, torch.Tensor]:
    """The 256x256 ConvRot matrix R (w_rot = w @ R per group) and its inverse."""
    from comfy_kitchen.backends.eager.quantization import rotate_int8_convrot_weight
    r = rotate_int8_convrot_weight(torch.eye(CONVROT_GROUP, device=dev), CONVROT_GROUP).double()
    return r.float(), torch.linalg.inv(r).float()


def quant_int8ck(w: torch.Tensor):
    """sglang int8ck.quantize_convrot_int8: int8 [N, K] rotated along K, fp32 [N, 1] row scale."""
    from comfy_kitchen.backends.eager.quantization import rotate_int8_convrot_weight
    w_rot = rotate_int8_convrot_weight(w.float(), CONVROT_GROUP)
    scale = w_rot.abs().amax(dim=1, keepdim=True).clamp(min=1e-12) / 127.0
    return (w_rot / scale).round().clamp(-128, 127).to(torch.int8), scale.contiguous()


def _fq_int(x: torch.Tensor, bits: int, group: int) -> torch.Tensor:
    n, k = x.shape
    g = group if group and k % group == 0 else k
    xg = x.view(n, k // g, g)
    qmax = 2 ** (bits - 1) - 1
    s = xg.abs().amax(-1, keepdim=True).clamp_min(1e-12) / qmax
    return ((xg / s).round().clamp(-qmax, qmax) * s).view(n, k)


def _fq_fp8_row(x: torch.Tensor) -> torch.Tensor:
    s = x.abs().amax(-1, keepdim=True).clamp_min(1e-12) / 448.0
    return (x / s).to(torch.float8_e4m3fn).float() * s


def _fq_nvfp4(x: torch.Tensor, amax: torch.Tensor | None = None, search: bool = False,
              col_w: torch.Tensor | None = None) -> torch.Tensor:
    """analysis/quant_nvfp4.py on one [N, K] tensor (global scale amax / (6 * 448)); `amax` of the
    whole tensor when x is a row chunk of it. `search`: per block, the e4m3 scale of
    amax_block / 6 * f over f in NVFP4_SEARCH with the least squared error (f = 1 is plain RTN);
    `col_w` [K] weights each input column's squared error."""
    n, k = x.shape
    s2 = (x.abs().amax() if amax is None else amax).clamp_min(1e-12) / (6.0 * 448.0)
    xb = x.view(n, k // 16, 16)
    raw = xb.abs().amax(-1) / (6.0 * s2)
    grid = E2M1.to(x.device)
    mids = (grid[1:] + grid[:-1]) / 2
    best, best_err = None, None
    cw = None if col_w is None else col_w.float().view(1, k // 16, 16)
    for f in (NVFP4_SEARCH if search else (1.0,)):
        bs = (raw * f).clamp_max(448.0).to(torch.float8_e4m3fn).float() * s2
        q = torch.where(bs[..., None] > 0, xb / bs[..., None].clamp_min(1e-30), torch.zeros((), device=x.device))
        y = grid[torch.bucketize(q.abs(), mids)] * q.sign() * bs[..., None]
        if best is None:
            best = y
            if search:
                best_err = (y - xb).pow(2).sum(-1) if cw is None else ((y - xb).pow(2) * cw).sum(-1)
            continue
        err = (y - xb).pow(2).sum(-1) if cw is None else ((y - xb).pow(2) * cw).sum(-1)
        m = err < best_err
        best_err = torch.where(m, err, best_err)
        best = torch.where(m[..., None], y, best)
    return best.view(n, k)


CHUNK_ROWS = 16384  # rows per fp32 temporary: lm_head [248320, 2048] is 2 GB in fp32 at once


def fake_quant(w: torch.Tensor, fmt: str, rot=None, col_w: torch.Tensor | None = None) -> torch.Tensor:
    """Weight-only quantize-dequantize, CHUNK_ROWS rows at a time; returns w's dtype. `col_w`
    (nvfp4a only): per input column weights of the block-scale search."""
    if ACT_FMT_RE.match(fmt):
        if col_w is None:
            raise ValueError(f"{fmt}: needs channel weights")
        fmt = "nvfp4a"
    rotated = fmt.endswith("r")
    base = fmt[:-1] if rotated else fmt
    n, k = w.shape
    if rotated and k % CONVROT_GROUP:
        raise ValueError(f"{fmt}: K={k} is not a multiple of {CONVROT_GROUP}")
    if base.startswith("nvfp4") and k % 16:
        raise ValueError(f"nvfp4: K={k} is not a multiple of 16")

    def prep(rows):
        x = rows.float()
        if rotated:
            x = (x.view(-1, k // CONVROT_GROUP, CONVROT_GROUP) @ rot[0]).view(-1, k)
        return x

    amax = None
    if base.startswith("nvfp4"):  # per-tensor global scale: amax over every chunk first
        amax = torch.stack([prep(w[i:i + CHUNK_ROWS]).abs().amax() for i in range(0, n, CHUNK_ROWS)]).amax()
    out = torch.empty_like(w)
    for i in range(0, n, CHUNK_ROWS):
        x = prep(w[i:i + CHUNK_ROWS])
        if base == "jit":
            g = torch.Generator(device=x.device).manual_seed(i)
            y = x * (1 + JIT * torch.randn(x.shape, generator=g, device=x.device))
        elif base == "int8":
            y = _fq_int(x, 8, 0)
        elif base == "fp8":
            y = _fq_fp8_row(x)
        elif base.startswith("nvfp4"):
            y = _fq_nvfp4(x, amax, search=base in ("nvfp4s", "nvfp4a"), col_w=col_w if base == "nvfp4a" else None)
        else:
            bits, group = map(int, re.match(r"int(\d)g(\d+)", base).groups())
            y = _fq_int(x, bits, group)
        if rotated:
            y = (y.view(-1, k // CONVROT_GROUP, CONVROT_GROUP) @ rot[1]).view(-1, k)
        out[i:i + CHUNK_ROWS] = y.to(w.dtype)
    return out


class CkLinear(nn.Module):
    """W8A8 int8 ConvRot, the kernel sglang's CkInt8LinearMethod calls."""

    def __init__(self, w: torch.Tensor):
        super().__init__()
        if w.shape[1] % CONVROT_GROUP:
            raise ValueError(f"int8ck: K={w.shape[1]} is not a multiple of {CONVROT_GROUP}")
        qs = [quant_int8ck(w[i:i + CHUNK_ROWS]) for i in range(0, w.shape[0], CHUNK_ROWS)]  # rows independent
        self.q, self.scale = torch.cat([q for q, _ in qs]), torch.cat([s for _, s in qs])
        self.weight = w  # unused; dtype and shape for callers that read .weight

    def forward(self, x):
        import comfy_kitchen
        shape = (*x.shape[:-1], self.q.shape[0])
        if x.numel() == 0:
            return x.new_empty(shape)
        return comfy_kitchen.int8_linear(x.reshape(-1, x.shape[-1]), self.q, self.scale, bias=None,
                                         out_dtype=x.dtype, convrot=True,
                                         convrot_groupsize=CONVROT_GROUP).reshape(shape)


def quant_experts(t: torch.Tensor, fmt: str, rot, col_w: torch.Tensor | None = None) -> torch.Tensor:
    """[E, out, in] routed experts, each expert its own tensor (its own nvfp4 global scale);
    `col_w` [E, in] for nvfp4a."""
    if fmt == "int8ck":
        raise SystemExit("experts: int8ck is a linear kernel; use a weight-only format")
    return torch.stack([fake_quant(t[e], fmt, rot, None if col_w is None else col_w[e]) for e in range(t.shape[0])])


class ExpertStats:
    """Per source, per expert: sums of r^2 x^2 over routed inputs of gate_up (x) and down
    (act(gate) * up), and routed token counts. Fed by a forward pre-hook on the experts module."""

    def __init__(self):
        self.src = None
        self.s: dict[str, dict[str, torch.Tensor]] = {}

    def hook(self, mod, args):
        x, idx, wts = args[0], args[1], args[2]
        E = mod.gate_up_proj.shape[0]
        st = self.s.setdefault(self.src, {
            "gu": torch.zeros(E, x.shape[-1], device=x.device), "dn": torch.zeros(E, mod.down_proj.shape[-1], device=x.device),
            "n": torch.zeros(E, device=x.device)})
        x = x.reshape(-1, x.shape[-1]).float()
        flat_e, r2 = idx.reshape(-1), wts.reshape(-1).float().pow(2)
        tok = torch.arange(x.shape[0], device=x.device).repeat_interleave(idx.shape[-1])
        st["gu"].index_add_(0, flat_e, r2[:, None] * x.pow(2)[tok])
        st["n"].index_add_(0, flat_e, torch.ones_like(r2))
        for e in torch.unique(flat_e).tolist():
            m = flat_e == e
            g, u = F.linear(x[tok[m]].to(mod.gate_up_proj.dtype), mod.gate_up_proj[e]).float().chunk(2, -1)
            st["dn"][e] += (r2[m][:, None] * (mod.act_fn(g) * u).pow(2)).sum(0)

    def weights(self, src: str) -> dict[str, torch.Tensor]:
        """Channel weights [E, in] per expert tensor, each row normalized to mean 1."""
        if src == "all":
            parts = list(self.s.values())
            st = {k: sum(p[k] for p in parts) for k in ("gu", "dn", "n")}
        elif src in self.s:
            st = self.s[src]
        else:
            raise SystemExit(f"nvfp4a~{src}: no statistics for {src!r} (sources: {', '.join(self.s)})")
        out = {}
        for key, name in (("gu", "gate_up_proj"), ("dn", "down_proj")):
            v = st[key] / st[key].mean(-1, keepdim=True).clamp_min(1e-30)  # per expert, mean 1
            g = st[key].sum(0)
            g = g / g.mean().clamp_min(1e-30)
            a = (st["n"] / (st["n"] + CALIB_PRIOR))[:, None]
            out[name] = torch.where(st["n"][:, None] > 0, a * v + (1 - a) * g, g)
        return out


def quantized_module(lin: nn.Linear, fmt: str, rot) -> nn.Module:
    if fmt == "int8ck":
        return CkLinear(lin.weight.data)
    q = nn.Linear(lin.in_features, lin.out_features, bias=lin.bias is not None, device="meta")
    q.weight = nn.Parameter(fake_quant(lin.weight.data, fmt, rot), requires_grad=False)
    if lin.bias is not None:
        q.bias = lin.bias
    return q


# ---------------------------------------------------------------- configs

class Rule:
    def __init__(self, s: str):
        m = re.match(r"^([^@:]+)(?:@([\d,\-]+))?:(\S+)$", s)
        if not m:
            raise SystemExit(f"bad rule {s!r}: PART[@LAYERS]:FMT")
        self.part, layers, self.fmt = m.group(1), m.group(2), check_fmt(m.group(3))
        self.layers = None
        if layers:
            self.layers = set()
            for a in layers.split(","):
                lo, _, hi = a.partition("-")
                self.layers.update(range(int(lo), int(hi or lo) + 1))

    def matches(self, name: str, layer: int | None) -> bool:
        if self.layers is not None and (layer is None or layer not in self.layers):
            return False
        if self.part == "experts":
            return ".mlp.experts." in name
        part = sweep_part(name)
        if self.part == "dense":
            return part.startswith("proj_")
        return self.part == part or (self.part not in PARTS and self.part in name)


def parse_configs(a) -> dict[str, list[Rule]]:
    cfgs: dict[str, list[Rule]] = {"base": []}
    for fmt in (f for f in a.each.split(",") if f):
        check_fmt(fmt)
        for part in ("dense",) + PARTS:
            if part == "router" and fmt == "int8ck":
                continue
            cfgs[f"{part}:{fmt}"] = [Rule(f"{part}:{fmt}")]
    for spec in a.cfg:
        name, eq, rules = spec.partition("=")
        if not eq:
            name, rules = spec, spec
        cfgs[name] = [Rule(r) for r in rules.split("+")]
        if any(ACT_FMT_RE.match(r.fmt) and r.part != "experts" for r in cfgs[name]):
            raise SystemExit("nvfp4a~SRC is for the `experts` part only")
        if any(r.fmt == "int8ck" and r.part == "router" for r in cfgs[name]):
            raise SystemExit("the router has no int8ck path; use a weight-only format")
    return cfgs


def fmt_for(rules: list[Rule], name: str, layer: int | None) -> str:
    fmt = "bf16"
    for r in rules:  # the last matching rule wins
        if r.matches(name, layer):
            fmt = r.fmt
    return fmt


# ---------------------------------------------------------------- weights

class Weights:
    """Tensors by name over one or more folders; with several, the first folder holding a name wins
    (DENSE, PLE_FP8, then MODEL: MODEL's shard 11 also holds 8 bf16 n-gram shards)
    and a folder's index entries whose shard is absent are skipped."""

    def __init__(self, root: Path | list[Path], index: str = INDEX):
        roots = root if isinstance(root, list) else [root]
        self.root = roots[0]
        self.map: dict[str, str] = {}
        self._path: dict[str, Path] = {}
        for r in roots:
            for k, f in json.loads((r / index).read_text())["weight_map"].items():
                if k not in self._path and (len(roots) == 1 or (r / f).exists()):
                    self.map[k], self._path[k] = f, r / f
        self._h: dict[Path, object] = {}

    def path(self, k: str) -> Path:
        return self._path[k]

    def get(self, k: str) -> torch.Tensor:
        f = self._path[k]
        if f not in self._h:
            self._h[f] = safe_open(f, "pt", device="cpu")
        return self._h[f].get_tensor(k)

    def prefix(self, p: str) -> dict[str, torch.Tensor]:
        return {k[len(p):]: self.get(k) for k in self.map if k.startswith(p)}


def nvfp4_dequant(packed, scale, scale_2, dtype=torch.bfloat16, chunk=32) -> torch.Tensor:
    """[E, O, I/2] uint8 + [E, O, I/16] fp8 + [E] -> [E, O, I] on the GPU."""
    E, O, half = packed.shape
    out = torch.empty(E, O, half * 2, dtype=dtype, device=DEV)
    grid = E2M1.to(DEV)
    for e0 in range(0, E, chunk):
        p = packed[e0:e0 + chunk].to(DEV)
        code = torch.stack([p & 0xF, p >> 4], -1).flatten(-2).long()
        val = grid[code & 7] * torch.where(code >= 8, -1.0, 1.0)
        s = scale[e0:e0 + chunk].to(DEV).float().repeat_interleave(16, -1) * scale_2[e0:e0 + chunk].to(DEV)[:, None, None]
        out[e0:e0 + chunk] = (val * s).to(dtype)
    return out


class MemmapNgram(nn.Module):
    """route.py's n-gram table, read row by row from the shards (bf16, or fp8 e4m3 as make_ple.py
    stores it: the same values as the bf16 table's fp8 cast); fp8 e4m3 cast optional for bf16."""

    def __init__(self, w: Weights, layer: int, fp8: bool):
        super().__init__()
        pre = f"{LM}layers.{layer}.ple.ple_embedding.ngram_embedding.shard_"
        n = sum(1 for k in w.map if k.startswith(pre))
        self.parts, self.fp8 = [], fp8
        for i in range(n):
            k = f"{pre}{i}.weight"
            path = w.path(k)
            with open(path, "rb") as fh:
                hl = struct.unpack("<Q", fh.read(8))[0]
                h = json.loads(fh.read(hl))
            m = h[k]
            rows, dim = m["shape"]
            if i and (m["dtype"] == "F8_E4M3") != self.stored_fp8:
                raise SystemExit(f"{k}: n-gram shards of mixed dtypes")
            self.stored_fp8 = m["dtype"] == "F8_E4M3"
            assert m["dtype"] == "BF16" or (self.stored_fp8 and fp8), (k, m["dtype"], "fp8 table needs --ple-table fp8")
            dt = np.uint8 if self.stored_fp8 else np.uint16
            self.parts.append(np.memmap(path, dt, "r", offset=8 + hl + m["data_offsets"][0], shape=(rows, dim)))
        self.rows, self.dim = rows, dim
        self.weight = torch.empty(0)  # the model reads .weight.device

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        flat = ids.reshape(-1).cpu().numpy()
        out = np.empty((flat.size, self.dim), np.uint8 if self.stored_fp8 else np.uint16)
        shard, local = flat // self.rows, flat % self.rows
        for s in np.unique(shard):
            m = shard == s
            out[m] = self.parts[s][local[m]]
        if self.stored_fp8:
            return torch.from_numpy(out).to(DEV).view(torch.float8_e4m3fn).to(torch.bfloat16).reshape(*ids.shape, self.dim)
        t = torch.from_numpy(out.view(np.int16)).view(torch.bfloat16).to(DEV)
        if self.fp8:
            t = t.to(torch.float8_e4m3fn).to(torch.bfloat16)
        return t.reshape(*ids.shape, self.dim)


# ---------------------------------------------------------------- samples

def load_samples(tasks: list[str], limit: int) -> list[dict]:
    out = []
    for task in tasks:
        z = np.load(REF / f"{task}.npz")
        ids = list(z["ids"])
        for i, sid in enumerate(ids[: limit or None]):
            role = z[f"role_{i}"]
            if (role == 1).any():
                raise SystemExit(f"{task}/{sid} has image tokens; only text tasks are supported")
            out.append({"task": task, "id": str(sid), "tok": torch.from_numpy(z[f"tok_{i}"].astype(np.int64)),
                        "role": role})
    return out


def load_calib(npz_tasks: str, text_globs: str, text_tokens: int, chunk: int = 2048) -> list[dict]:
    """`calib` sequences, never scored: text tokens of analysis/out tasks (image tokens dropped)
    and up to `text_tokens` tokens of text files, cut into `chunk`-token pieces."""
    out = []
    for task in (t for t in npz_tasks.split(",") if t):
        z = np.load(REF / f"{task}.npz")
        for i, sid in enumerate(z["ids"]):
            tok = z[f"tok_{i}"][z[f"role_{i}"] != 1].astype(np.int64)
            out.append({"task": "calib", "id": f"{task}/{sid}", "tok": torch.from_numpy(tok[:chunk])})
    globs = [g for g in text_globs.split(",") if g]
    if globs:
        import glob as _glob
        from transformers import AutoTokenizer
        tk = AutoTokenizer.from_pretrained(MODEL / "tokenizer-compat")
        files = sorted(f for g in globs for f in _glob.glob(g, recursive=True))
        ids = tk.encode("\n\n".join(open(f, errors="ignore").read() for f in files))[:text_tokens]
        for j in range(0, len(ids), chunk):
            out.append({"task": "calib", "id": f"text/{j}", "tok": torch.tensor(ids[j:j + chunk])})
    return out


class Stop(Exception):
    pass


class Stub(nn.Module):
    def __init__(self, sink: dict):
        super().__init__()
        self.sink = sink

    def forward(self, hidden_states, **kw):
        self.sink["h"], self.sink["kw"] = hidden_states, kw
        raise Stop


# ---------------------------------------------------------------- run

def rel(a: torch.Tensor, b: torch.Tensor) -> float:
    """||a - b|| / ||b||, in fp32 CHUNK_ROWS rows at a time."""
    num = den = 0.0
    for i in range(0, b.shape[0], CHUNK_ROWS):
        x, y = a[i:i + CHUNK_ROWS].float(), b[i:i + CHUNK_ROWS].float()
        num += (x - y).pow(2).sum().item()
        den += y.pow(2).sum().item()
    return (num / max(den, 1e-60)) ** 0.5


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--cfg", action="append", default=[], help="NAME=PART[@LAYERS]:FMT[+...]")
    ap.add_argument("--each", default="", help="one config per part for each of these formats")
    ap.add_argument("--tasks", default="translate,tag2nl")
    ap.add_argument("--limit", type=int, default=0, help="samples per task (0 = all)")
    ap.add_argument("--layers", type=int, default=0, help="run only the first N layers (smoke)")
    ap.add_argument("--experts", choices=("nvfp4", "bf16"), default="nvfp4")
    ap.add_argument("--calib-npz", default="", help="analysis/out tasks whose text tokens (images dropped) form `calib`")
    ap.add_argument("--calib-text", default="", help="comma-separated globs of text files for `calib`")
    ap.add_argument("--calib-text-tokens", type=int, default=8192, help="tokens taken from --calib-text")
    ap.add_argument("--ple-table", choices=("fp8", "bf16"), default="fp8")
    ap.add_argument("--local-fmts", default="int8ck,int8,fp8,nvfp4,nvfp4r,int4g128,int4g128r,int4g32",
                    help="formats for the per-module table ('' = skip)")
    ap.add_argument("--local-rows", type=int, default=4096, help="input rows per module for the local table")
    ap.add_argument("--experts-impl", default="grouped_mm", help="transformers experts implementation")
    ap.add_argument("--head", action="store_true",
                    help="score logits even with --layers (smoke test of the head stage's memory)")
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()

    from transformers import AutoConfig
    from transformers.models.qwen4_moe import modeling_qwen4_moe as Q

    torch.manual_seed(0)
    t0 = time.time()
    cfgs = parse_configs(a)
    local_fmts = [check_fmt(f) for f in a.local_fmts.split(",") if f]
    rot = rotation(DEV)
    print(f"{len(cfgs)} configs: {', '.join(cfgs)}", flush=True)

    cfg = AutoConfig.from_pretrained(MODEL)
    tcfg = cfg.text_config
    tcfg._attn_implementation = "sdpa"
    if a.experts_impl:
        tcfg._experts_implementation = a.experts_impl
    n_layers = a.layers or tcfg.num_hidden_layers
    full = n_layers == tcfg.num_hidden_layers
    score = full or a.head
    w = Weights([DENSE, PLE_FP8, MODEL])
    we = Weights(EXPERTS, EXPERTS_INDEX) if a.experts == "nvfp4" else None
    if we and any(r.part == "experts" for rules in cfgs.values() for r in rules):
        raise SystemExit("`experts` rules quantize the bf16 experts: add --experts bf16")

    # ---- front: embedding and per-sample layer kwargs
    samples = load_samples(a.tasks.split(","), a.limit)
    act_srcs = {m.group(1) for rules in cfgs.values() for r in rules if (m := ACT_FMT_RE.match(r.fmt))}
    calib = load_calib(a.calib_npz, a.calib_text, a.calib_text_tokens) if act_srcs & {"calib", "all"} else []
    if act_srcs & {"calib"} and not calib:
        raise SystemExit("nvfp4a~calib needs --calib-npz or --calib-text")
    with torch.device("meta"):
        tm = Q.Qwen4MoeTextModel(tcfg)
    tm.embed_tokens = nn.Embedding.from_pretrained(w.get(LM + "embed_tokens.weight").to(DEV))
    tm.rotary_emb = Q.Qwen4MoeTextRotaryEmbedding(tcfg).to(DEV)
    sink: dict = {}
    tm.layers = nn.ModuleList([Stub(sink)] + [nn.Identity() for _ in range(tcfg.num_hidden_layers - 1)])
    base_h, calib_h = [], []
    for s in samples + calib:
        with torch.no_grad():
            try:
                tm(input_ids=s["tok"][None].to(DEV), use_cache=False)
            except Stop:
                pass
        s["kw"] = dict(sink["kw"])
        (calib_h if s["task"] == "calib" else base_h).append(sink["h"].to(torch.bfloat16))
    del tm, sink
    torch.cuda.empty_cache()
    same = {c: True for c in cfgs}  # stream still identical to base's
    H: dict[str, list | None] = {c: None for c in cfgs}
    H["base"] = base_h
    ntok = sum(len(s["tok"]) for s in samples)
    print(f"[{time.time() - t0:5.0f}s] {len(samples)} samples, {ntok} tokens"
          + (f"; calib {len(calib)} sequences, {sum(len(s['tok']) for s in calib)} tokens" if calib else ""), flush=True)

    res = {c: {"rules": [f"{r.part}{'@' + ','.join(map(str, sorted(r.layers))) if r.layers else ''}:{r.fmt}"
                         for r in rules], "router": [], "drift": []} for c, rules in cfgs.items()}
    local: list[dict] = []
    idx_hook: dict = {}

    def capture_idx(_m, _i, o):
        idx_hook["idx"] = o[2]

    for li in range(n_layers):
        tl = time.time()
        with torch.device("meta"):
            layer = Q.Qwen4MoeTextDecoderLayer(tcfg, li)
        pre = f"{LM}layers.{li}."
        sd = {k: v for k, v in w.prefix(pre).items()
              if "ngram_embedding.shard_" not in k and not (we and ".experts." in k)}
        if we:
            ep = pre + "mlp.experts."
            for n in ("gate_up_proj", "down_proj"):
                sd[f"mlp.experts.{n}"] = nvfp4_dequant(we.get(ep + n), we.get(ep + n + "_scale"),
                                                       we.get(ep + n + "_scale_2"))
        if layer.ple is not None:
            layer.ple.ple_embedding.ngram_embedding = MemmapNgram(w, li, a.ple_table == "fp8")
        sd = {k: v.to(DEV, torch.bfloat16) if v.is_floating_point() else v.to(DEV) for k, v in sd.items()}
        r_ = layer.load_state_dict(sd, strict=False, assign=True)
        bad = [k for k in r_.missing_keys if "ngram_embedding" not in k]
        assert not bad and not r_.unexpected_keys, (bad, r_.unexpected_keys)
        for buf_name, buf in list(layer.named_buffers()):  # n-gram hash buffers built on meta
            assert buf.device.type != "meta", buf_name
        layer.eval()
        del sd
        linears = {n: m for n, m in layer.named_modules() if isinstance(m, nn.Linear)}
        ckpt = {n: f"{pre}{n}.weight" for n in linears}
        ckpt[ROUTER] = f"{pre}{ROUTER}.weight"
        gate_w = layer.mlp.gate.weight
        tload = time.time() - tl

        # base pass, with router indices and (subsampled) inputs of every linear in a quantizable part
        acts: dict[str, list] = defaultdict(list)
        hooks = [layer.mlp.gate.register_forward_hook(capture_idx)]
        if local_fmts:
            per = max(1, a.local_rows // len(samples))

            def grab(name):
                def f(_m, inp):
                    x = inp[0].reshape(-1, inp[0].shape[-1])
                    sel = torch.randperm(x.shape[0], device=x.device)[:per]
                    acts[name].append(x[sel].detach())
                return f
            hooks += [m.register_forward_pre_hook(grab(n)) for n, m in linears.items()]
            hooks.append(layer.mlp.gate.register_forward_pre_hook(grab(ROUTER)))
        estats = ExpertStats() if act_srcs else None
        if estats:
            hooks.append(layer.mlp.experts.register_forward_pre_hook(estats.hook))
        base_idx, new_base = [], []
        with torch.no_grad():
            for s, h in zip(samples, H["base"]):
                if estats:
                    estats.src = s["task"]
                new_base.append(layer(h, **s["kw"]))
                base_idx.append(idx_hook["idx"].reshape(-1, 8))
            if calib:  # base stream only, for the statistics
                estats.src = "calib"
                calib_h = [layer(h, **s["kw"]) for s, h in zip(calib, calib_h)]
        acts_w = {}
        for src_ in act_srcs:
            acts_w[src_] = estats.weights(src_)
        for hk in hooks:
            hk.remove()
        layer.mlp.gate.register_forward_hook(capture_idx)
        res["base"]["router"].append(1.0)
        res["base"]["drift"].append(0.0)

        # configs
        qcache: dict[tuple[str, str], nn.Module] = {}
        for c, rules in cfgs.items():
            if c == "base":
                continue
            plan = {n: f for n in linears if (f := fmt_for(rules, ckpt[n], li)) != "bf16"}
            gate_fmt = fmt_for(rules, ckpt[ROUTER], li)
            exp_fmt = fmt_for([r for r in rules if r.part == "experts"], f"{pre}mlp.experts.", li)
            if not plan and gate_fmt == "bf16" and exp_fmt == "bf16" and same[c]:
                H[c] = None
                res[c]["router"].append(1.0)
                res[c]["drift"].append(0.0)
                continue
            src = H["base"] if same[c] else H[c]
            orig = {}
            for n, f in plan.items():
                if (n, f) not in qcache:
                    qcache[(n, f)] = quantized_module(linears[n], f, rot)
                parent_name, _, attr = n.rpartition(".")
                parent = layer.get_submodule(parent_name) if parent_name else layer
                orig[n] = (parent, attr, getattr(parent, attr))
                setattr(parent, attr, qcache[(n, f)])
            if gate_fmt != "bf16":
                if (ROUTER, gate_fmt) not in qcache:
                    qcache[(ROUTER, gate_fmt)] = nn.Parameter(fake_quant(gate_w.data, gate_fmt, rot), requires_grad=False)
                layer.mlp.gate.weight = qcache[(ROUTER, gate_fmt)]
            exp_orig = {}
            if exp_fmt != "bf16":  # one config per expert format: quantized here, dropped after
                m_ = ACT_FMT_RE.match(exp_fmt)
                for n in ("gate_up_proj", "down_proj"):
                    exp_orig[n] = getattr(layer.mlp.experts, n)
                    cw = acts_w[m_.group(1)][n] if m_ else None
                    setattr(layer.mlp.experts, n, nn.Parameter(quant_experts(exp_orig[n].data, exp_fmt, rot, cw),
                                                               requires_grad=False))
            outs, agree, tok, num, den = [], 0.0, 0, 0.0, 0.0
            with torch.no_grad():
                for s, h, hb, ib in zip(samples, src, new_base, base_idx):
                    o = layer(h, **s["kw"])
                    ic = idx_hook["idx"].reshape(-1, 8)
                    agree += (ic[:, :, None] == ib[:, None, :]).any(-1).float().sum().item() / 8
                    tok += ib.shape[0]
                    num += (o.float() - hb.float()).pow(2).sum().item()
                    den += hb.float().pow(2).sum().item()
                    outs.append(o)
            for parent, attr, m in orig.values():
                setattr(parent, attr, m)
            layer.mlp.gate.weight = gate_w
            for n, p_ in exp_orig.items():
                setattr(layer.mlp.experts, n, p_)
            del exp_orig
            H[c], same[c] = outs, False
            res[c]["router"].append(agree / tok)
            res[c]["drift"].append((num / den) ** 0.5)
        H["base"] = new_base
        del qcache, acts_w, estats

        # local table: each module alone, on the base stream's inputs
        for n, xs in acts.items():
            x = torch.cat(xs)[: a.local_rows]
            if n == ROUTER:
                lin = nn.Linear(gate_w.shape[1], gate_w.shape[0], bias=False, device="meta")
                lin.weight = gate_w
            else:
                lin = linears[n]
            ref = F.linear(x.float(), lin.weight.float())
            row = {"layer": li, "module": n, "part": sweep_part(ckpt[n]), "shape": list(lin.weight.shape),
                   "rows": x.shape[0], "bf16_out": rel(F.linear(x, lin.weight), ref)}
            for f in local_fmts:
                if n == ROUTER and f == "int8ck":
                    continue
                try:
                    q = quantized_module(lin, f, rot)
                except ValueError:
                    continue
                row[f] = rel(q(x), ref)
                if f != "int8ck":
                    row[f + "_w"] = rel(q.weight, lin.weight)
            local.append(row)
        del acts, layer, linears
        torch.cuda.empty_cache()
        drift = "  ".join(f"{c} {res[c]['drift'][-1]:.4f}/{res[c]['router'][-1]:.3f}"
                          for c in cfgs if c != "base" and not same[c])
        print(f"[{time.time() - t0:5.0f}s] layer {li:2d} load {tload:4.1f}s run {time.time() - tl - tload:5.1f}s"
              f"  drift/router: {drift or '-'}", flush=True)

    def save(stage):
        if a.out:
            a.out.parent.mkdir(parents=True, exist_ok=True)
            a.out.write_text(json.dumps({"stage": stage, "args": {k: str(v) for k, v in vars(a).items()},
                                         "samples": [f"{s['task']}/{s['id']}" for s in samples],
                                         "configs": res, "local": local}, indent=1))

    for c in cfgs:
        res[c]["router_mean"] = float(np.mean(res[c]["router"]))
        res[c]["drift_final"] = res[c]["drift"][-1]
    save("layers")  # kept if the head stage fails

    # ---- head: answer NLL, KL vs base, top-1
    if score:
        with torch.device("meta"):
            mixer = Q.Qwen4MoeTextGatedResidual(tcfg, use_combine=False)
        mixer.load_state_dict({k: v.to(DEV, torch.bfloat16) for k, v in
                               w.prefix(LM + "hyper_connection_mixer.").items()}, assign=True)
        head = nn.Linear(tcfg.hidden_size, tcfg.vocab_size, bias=False, device="meta")
        head.weight = nn.Parameter(w.get("lm_head.weight").to(DEV, torch.bfloat16), requires_grad=False)
        mixer_lin = {n: m for n, m in mixer.named_modules() if isinstance(m, nn.Linear)}
        heads: dict[str, nn.Module] = {"bf16": head}
        mixers: dict[str, nn.Module] = {}

        def mixer_for(rules):
            plan = {n: f for n in mixer_lin
                    if (f := fmt_for(rules, f"{LM}hyper_connection_mixer.{n}.weight", None)) != "bf16"}
            key = json.dumps(plan, sort_keys=True)
            if key not in mixers:
                m = Q.Qwen4MoeTextGatedResidual(tcfg, use_combine=False).to(DEV, torch.bfloat16)
                m.load_state_dict(mixer.state_dict())
                for n, f in plan.items():
                    setattr(m, n, quantized_module(mixer_lin[n], f, rot))
                mixers[key] = m
            return mixers[key]

        # final mixer on the answer positions only; the [T, 4 * 2048] streams are then freed
        pos_of = [torch.from_numpy(np.nonzero(s["role"][1:] == 2)[0]).to(DEV) for s in samples]  # p predicts p + 1
        A: dict[str, list] = {}
        with torch.no_grad():
            for c, rules in cfgs.items():
                src = H["base"] if same[c] or H[c] is None else H[c]
                A[c] = [mixer_for(rules)(h[0, pos]) for h, pos in zip(src, pos_of)]
        del H
        mixers.clear()
        torch.cuda.empty_cache()

        head_rows = []
        stats = {c: defaultdict(lambda: defaultdict(list)) for c in cfgs}
        with torch.no_grad():
            for i, s in enumerate(samples):
                pos = pos_of[i]
                tgt = s["tok"].to(DEV)[pos + 1]
                hb = A["base"][i]
                if local_fmts and i < 4:
                    head_rows.append(hb[: max(1, a.local_rows // 4)])
                for c, rules in cfgs.items():
                    hf = fmt_for(rules, "lm_head.weight", None)
                    if hf not in heads:
                        heads[hf] = quantized_module(head, hf, rot)
                    hc = A[c][i]
                    st = stats[c][s["task"]]
                    nll, kl, top1, agree = [], [], [], []
                    for j in range(0, len(pos), 256):
                        lb = torch.log_softmax(heads["bf16"](hb[j:j + 256]).float(), -1)
                        lc = torch.log_softmax(heads[hf](hc[j:j + 256]).float(), -1)
                        t = tgt[j:j + 256]
                        nll.append(-lc.gather(1, t[:, None])[:, 0])
                        kl.append((lb.exp() * (lb - lc)).sum(-1))
                        top1.append(lc.argmax(-1) == t)
                        agree.append(lc.argmax(-1) == lb.argmax(-1))
                    st["nll"].append(torch.cat(nll).mean().item())
                    st["kl"].append(torch.cat(kl).mean().item())
                    st["top1"].append(torch.cat(top1).float().mean().item())
                    st["agree"].append(torch.cat(agree).float().mean().item())
        for c in cfgs:
            res[c]["tasks"] = {}
            for task, st in stats[c].items():
                b = stats["base"][task]["nll"]
                d = [x - y for x, y in zip(st["nll"], b)]
                res[c]["tasks"][task] = {
                    "n": len(st["nll"]), "nll": float(np.mean(st["nll"])), "dnll": float(np.mean(d)),
                    "dnll_absmax": float(np.max(np.abs(d))), "kl": float(np.mean(st["kl"])),
                    "top1": float(np.mean(st["top1"])), "agree": float(np.mean(st["agree"]))}
        del A, hb, hc
        heads = {"bf16": head}
        torch.cuda.empty_cache()
        if local_fmts and head_rows:
            x = torch.cat(head_rows)
            ref = F.linear(x.float(), head.weight.float())
            row = {"layer": None, "module": "lm_head", "part": "lm_head", "shape": list(head.weight.shape),
                   "rows": x.shape[0], "bf16_out": rel(F.linear(x, head.weight), ref)}
            for f in local_fmts:
                q = quantized_module(head, f, rot)
                row[f] = rel(q(x), ref)
                if f != "int8ck":
                    row[f + "_w"] = rel(q.weight, head.weight)
                del q
            local.append(row)

    # ---- report
    print(f"\n== end to end ({n_layers} layers{'' if score else ', no logits'}), vs base ==")
    tasks = list(dict.fromkeys(s["task"] for s in samples))
    hdr = f"{'config':34s} {'router':>7s} {'drift':>7s}"
    if score:
        hdr += "".join(f" | {t[:9]:>9s} {'dNLL':>7s} {'max|d|':>7s} {'KL':>7s} {'agree':>6s}" for t in tasks)
    print(hdr)
    for c in cfgs:
        r = res[c]
        line = f"{c:34s} {r['router_mean']:7.4f} {r['drift_final']:7.4f}"
        if score:
            for t in tasks:
                x = r["tasks"][t]
                line += f" | {x['nll']:9.4f} {x['dnll']:+7.4f} {x['dnll_absmax']:7.4f} {x['kl']:7.4f} {x['agree']:6.3f}"
        print(line)
    if local:
        print("\n== local output rel err (mean over layers / max), each module alone on base inputs ==")
        by_part = defaultdict(list)
        for row in local:
            p = row["part"]
            if p == "layers_rest":
                p += "." + row["module"].rsplit(".", 1)[-1]
            by_part[p].append(row)
        print(f"{'part':34s} {'n':>4s} " + " ".join(f"{f:>15s}" for f in ["bf16"] + local_fmts))
        for p, rows in sorted(by_part.items()):
            cells = []
            for f in ["bf16_out"] + local_fmts:
                v = [r[f] for r in rows if f in r]
                cells.append(f"{np.mean(v):.4f}/{np.max(v):.4f}" if v else "-")
            print(f"{p:34s} {len(rows):4d} " + " ".join(f"{x:>15s}" for x in cells))
    print(f"done {time.time() - t0:.0f}s", flush=True)
    save("done")
    if a.out:
        print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
