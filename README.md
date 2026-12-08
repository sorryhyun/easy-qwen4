# qwen4: Qwen4-35B-A3B on one RTX 5070 Ti

This project serves Qwen4-35B-A3B on one 16 GB RTX 5070 Ti (Blackwell, sm_120), using a local SGLang fork. You get an OpenAI-compatible API and a small chat UI with image input.

The model is a 35B-parameter mixture of experts with about 3B active per token:

- 40 layers: 30 Gated DeltaNet (linear attention) and 10 sparse full-attention (QSA) layers.
- 256 routed experts per layer, top-8.
- A per-layer n-gram embedding (PLE), hyper-connections and a vision tower.

The weights do not fit on the card, so the model is split across the GPU and host memory:

- **Routed experts**: NVFP4 in pinned host memory. Each layer keeps its K most recently used experts on the GPU and pages the rest in over PCIe.
- **PLE n-gram table**: fp8 in pinned host memory (19 GiB).
- **Dense linears**: int8 on the GPU. The memory this frees goes to more resident experts.
- **KV cache**: fp4.

How each part is quantized, and what it costs in quality: [`quant.md`](quant.md). Status and next steps: [`plan.md`](plan.md).

## Results

Default variant, `--mem 0.7`, 8K context, up to 4 requests. Measured with dense quantized at load, which loads the same int8 values as the stored folder:

- **Resident experts**: K = 56 of 256 per layer (was 31 with bf16 dense). With the token embedding in pinned host memory and `lm_head` int8 (both the default since 2026-12-07): K = 85, decode 109-120 tok/s at batch 1 and 146-161 total at batch 2; answer NLL stays within the boot-to-boot spread (`quant.md`). With the hyper-connection mix weights int8 too: K = 88, decode 112-133 tok/s at batch 1 and 196-199 total at batch 2.
- **Decode**: 86-97 tok/s at batch 1; 107-144 tok/s total at batch 2; 95-119 at batch 4. Batch-1 expert hit rate is 0.89-0.92.
- **Prefill**: about 3,600 tok/s for a 2K-token prompt (TTFT 0.57 s); 1.04 s for 4K tokens.
- **MTP speculative decoding** (NEXTN, top-k 1, `PAGED=56 MEM=0.75`, `SGLANG_ENABLE_EMBED_REPLICATION=1` so the draft's lm_head copy is freed before KV sizing) does not pay off: each verify step routes 2-3 tokens, so distinct experts per layer go from 8 to 12-16 and the hit rate falls. Batch 1: 89-104 tok/s with 2 draft tokens (accept length 1.6-1.8), 69-76 with 3 (2.1-2.3), against 86-97 without; batch 2 is slower in both (`runs/bench-mtp{2,3}-k56.json`).
- **128K context** (2026-12-07): `MEM=0.8 CTX=131072 make launch ARGS="--max-running-requests 2"` gives K = 87, 14.7-15.0 GB of VRAM and 1.54 GB free after boot. Prompts are sglang-src's docs (`bench_decode.py --text`; `runs/bench-mem0.8-ctx128k-req2-k87.json`).
  - Batch-1 decode is 89-115 tok/s from 1K to 128K. TTFT is 2.7 s at 8K, 11 s at 32K and 45 s at 128K. Two long requests at once share the GPU with the other's prefill, so their decode falls to 29-48 tok/s each.
  - `MEM=0.85` leaves 0.75 GB after boot, and a prefill CUDA graph launch ran out of memory twice (4 and 2 requests). Auto K takes whatever the KV cache does not, so fewer requests do not leave more room; only `MEM` does. With the prefill graphs off, `MEM=0.85` runs (K = 99 with 2 requests, decode 95-122 tok/s, TTFT 54 s at 128K; `runs/bench-mem0.85-ctx128k-req2-k99.json`).
- **Pre-copy of predicted experts is off** (`SGLANG_PAGED_EXPERTS_PRECOPY=1` turns it on). Measured 2026-12-07 at K = 63:
  - Its side-stream gather slows the `hc_mix` persistent kernel (grid barrier, one CTA per SM) from 15 to 85 µs and int8 GEMV 1.6x. Its predictions are 43% right, and the demand hit rate does not rise.
  - At equal misses it costs 2.0-2.3 ms/token at bs 1 (0.5-0.9 ms/step at bs 2). Off, bs 1 is ms/token ≈ 7.4 + 2.9 × misses/layer/step: one miss is 73 µs, all of it exposed.
  - The page-in copy runs at the link limit: 1.77 MB/expert in 71 µs, 25 GB/s, on PCIe 4.0 x16 (the 5600X caps the link at Gen4). Any grid from 32 to 2048 blocks, or the copy engine, gives the same.
  - Benches: `runs/bench-precopy-{on,off,off-r2,b8}-k63.json`.
- **Quality**: on 20 samples the router agreement with the fp32 reference is 0.909 (translate) and 0.881 (tag2nl). NLL and top-1 match bf16 dense within run-to-run noise.
- **Per-part quantization, offline** (`make sweep`, 3 min, no server): every 8-bit format on every dense part is at the noise floor of a 1-ulp weight jitter (KL vs bf16 0.02-0.04). 4-bit costs 2-3x that on GDN and attention and stays near it on the shared expert and PLE projections. The bf16 `layers_rest` (0.64 GiB) could go int8 for free (`quant.md`).

## Setup

Requires:

- CUDA 13.2 toolkit (`/usr/local/cuda-13.2`) and a Rust toolchain (`~/.cargo/env`) for sglang's extensions.
- The comfy-kitchen wheel at `~/comfy-kitchen/dist/`.

```bash
source ~/.cargo/env
uv sync          # .venv from pyproject.toml / uv.lock: torch 2.14.1+cu132, sglang-src editable, comfy-kitchen
```

The first server start JIT-compiles the Marlin MoE kernels for sm_120, which takes about 5 minutes. The results are cached in `~/.cache/sglang/jit`.

## Running

```bash
make launch      # server on :30000 + chat UI on http://127.0.0.1:30080, waits until healthy
make status | logs | stop
make check       # accuracy against the fp32 reference (tests/check_client.py)
make bench       # decode tok/s per context length and batch size (bench_decode.py)
make sweep SWEEP="--each int8ck,nvfp4"   # per-part quantization loss on the GPU, no server (scripts/quant_sweep.py)
```

- `make launch MODEL=DIR` serves another variant.
- `ARGS="..."` passes extra `launch_server` flags.
- `serve.sh` reads the environment variables `MEM`, `CTX`, `PAGED` and `TEXT_ONLY=1`. `TEXT_ONLY=1` drops the vision tower, which frees two resident experts' worth of VRAM.
- The API is at `http://127.0.0.1:30000/v1`.

## Weights

Everything lives on `data/` (NVMe). A variant folder is mostly symlinks to these parts:

| folder | contents | script |
|---|---|---|
| `Qwen4-35B-A3B/` | bf16 source checkpoint | |
| `Qwen4-35B-A3B-NVFP4-experts/` | routed experts, NVFP4 | upstream `analysis/quant_nvfp4.py` |
| `Qwen4-35B-A3B-PLE-fp8/` | n-gram table, fp8 | `scripts/make_ple.py` |
| `Qwen4-35B-A3B-dense/` | all other tensors, bf16 | `scripts/make_dense.py` |
| `Qwen4-35B-A3B-dense-int8/` | same, with the dense linears int8 and no `lm_head` | `scripts/make_dense_int8.py` |
| `Qwen4-35B-A3B-parts/` | `bf16/`: the dense folder's tensors, one file per part (`proj_gdn`, `proj_attn`, `proj_shared_expert`, `proj_ple`, `lm_head`, `embed_tokens`, `vision`, `layers_rest`, `mtp`); private Hub repo `sorryhyun/Qwen4-35B-A3B-parts` | `scripts/make_parts.py` |
| `qwen4-variants/nvfp4-ple-dense-int8/` | default variant | `scripts/make_variant.py OUT --nvfp4-experts --ple DIR --dense DIR --lm-head DIR` |
| `Qwen4-35B-A3B-lm-head-int8/` | `lm_head` int8 + row scales | `scripts/make_lm_head_int8.py` |
| `qwen4-variants/nvfp4-ple-dense/` | bf16 dense; int8 at load with `--quantization int8ck_nvfp4` | `scripts/make_variant.py` |

The repacked expert cache, `~/.cache/sglang/paged_experts`, is a symlink to `Qwen4-35B-A3B-NVFP4-paged/`. Each variant gets its own 17 GiB entry there, written on that variant's first start (and again after its weight files move: the key holds their real paths and mtimes).

## Layout

- `sglang-src/`: the SGLang fork, branch `qwen4-local`. Local changes:
  - expert loading from a second folder (`models/qwen4_exp.py`);
  - paged-expert hit/miss counters (`layers/moe/paged_experts/`);
  - the `int8ck_nvfp4` quantization (`layers/quantization/int8ck.py`).
  - pre-copy off by default, with env knobs (`layers/moe/paged_experts/precopy.py`);
  - the token embedding in pinned host memory, and the int8 `lm_head` option (`models/qwen4_exp.py`, `int8ck.py`).
- `scripts/`: weight builders, and `quant_sweep.py` (per-part quantization loss without the server; `quant.md`).
- `tests/`: unit tests that need no server (`test_int8ck.py`, `test_paged_stats.py`, `test_embed_lm_head.py`, `test_quant_sweep.py`) and server checks (`check_client.py`, `check_forward.py`).
- `serve.sh`, `Makefile`, `bench_decode.py`.
- `ui.py` + `web/`: the chat UI.
- `runs/`: logs, results, pid files.

Background analysis (in Korean): `data/Qwen4-35B-A3B/analysis.md` and `sglang.md`.
