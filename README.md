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

- **Resident experts**: K = 56 of 256 per layer (was 31 with bf16 dense).
- **Decode**: 86-97 tok/s at batch 1; 107-144 tok/s total at batch 2; 95-119 at batch 4. Batch-1 expert hit rate is 0.89-0.92.
- **Prefill**: about 3,600 tok/s for a 2K-token prompt (TTFT 0.57 s); 1.04 s for 4K tokens.
- **MTP speculative decoding** (NEXTN, top-k 1, `PAGED=56 MEM=0.75`, `SGLANG_ENABLE_EMBED_REPLICATION=1` so the draft's lm_head copy is freed before KV sizing) does not pay off: each verify step routes 2-3 tokens, so distinct experts per layer go from 8 to 12-16 and the hit rate falls. Batch 1: 89-104 tok/s with 2 draft tokens (accept length 1.6-1.8), 69-76 with 3 (2.1-2.3), against 86-97 without; batch 2 is slower in both (`runs/bench-mtp{2,3}-k56.json`).
- **Quality**: on 20 samples the router agreement with the fp32 reference is 0.909 (translate) and 0.881 (tag2nl). NLL and top-1 match bf16 dense within run-to-run noise.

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
```

- `make launch MODEL=DIR` serves another variant.
- `ARGS="..."` passes extra `launch_server` flags.
- `serve.sh` reads the environment variables `MEM`, `CTX`, `PAGED` and `TEXT_ONLY=1`. `TEXT_ONLY=1` drops the vision tower, which frees two resident experts' worth of VRAM.
- The API is at `http://127.0.0.1:30000/v1`.

## Weights

Everything lives on `data/`. A variant folder is mostly symlinks to these parts:

| folder | contents | script |
|---|---|---|
| `Qwen4-35B-A3B/` | bf16 source checkpoint | |
| `Qwen4-35B-A3B-NVFP4-experts/` | routed experts, NVFP4 | upstream `analysis/quant_nvfp4.py` |
| `Qwen4-35B-A3B-PLE-fp8/` | n-gram table, fp8 | `scripts/make_ple.py` |
| `Qwen4-35B-A3B-dense/` | all other tensors, bf16 | `scripts/make_dense.py` |
| `Qwen4-35B-A3B-dense-int8/` | same, with the dense linears int8 | `scripts/make_dense_int8.py` |
| `qwen4-variants/nvfp4-ple-dense-int8/` | default variant | `scripts/make_variant.py OUT --nvfp4-experts --ple DIR --dense DIR` |
| `qwen4-variants/nvfp4-ple-dense/` | bf16 dense; int8 at load with `--quantization int8ck_nvfp4` | same |

The repacked expert cache, `~/.cache/sglang/paged_experts`, is a symlink to `Qwen4-35B-A3B-NVFP4-paged/`. Each variant gets its own 17 GiB entry there, written on that variant's first start.

## Layout

- `sglang-src/`: the SGLang fork, branch `qwen4-local`. Local changes:
  - expert loading from a second folder (`models/qwen4_exp.py`);
  - paged-expert hit/miss counters (`layers/moe/paged_experts/`);
  - the `int8ck_nvfp4` quantization (`layers/quantization/int8ck.py`).
- `scripts/`: weight builders.
- `tests/`: unit tests that need no server (`test_int8ck.py`, `test_paged_stats.py`) and server checks (`check_client.py`, `check_forward.py`).
- `serve.sh`, `Makefile`, `bench_decode.py`.
- `ui.py` + `web/`: the chat UI.
- `runs/`: logs, results, pid files.

Background analysis (in Korean): `data/Qwen4-35B-A3B/analysis.md` and `sglang.md`.
