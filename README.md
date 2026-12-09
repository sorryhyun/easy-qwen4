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

How each part is quantized, and what it costs in quality: [`quant.md`](quant.md). Past measurements: [`history.md`](history.md).

## Speed

With the defaults (`MEM` 0.8, 128K context, 2 running requests; fp4 KV, 87 resident experts per layer), on an RTX 5070 Ti with a Ryzen 5600X (PCIe 4.0 x16) and 64 GB RAM. Prompts are sglang's docs (`bench_decode.py --text`, 256 new tokens):

| context | prefill | time to first token | decode, 1 request | decode, 2 requests (total) |
|---:|---:|---:|---:|---:|
| 1K | 2,100 tok/s | 0.47 s | 115 tok/s | 125 tok/s |
| 8K | 3,000 tok/s | 2.7 s | 92 tok/s | 78 tok/s |
| 32K | 2,900 tok/s | 11 s | 89 tok/s | |
| 128K | 2,800 tok/s | 45 s | 93 tok/s | |

Decode is bound by paging experts over PCIe: 81-92% of the experts a step routes to are already on the GPU. Two long requests at once share the GPU with each other's prefill, so from 8K on their decode falls to 29-48 tok/s each. Measured 2026-12-07; the current default boots with 89 resident experts.

## Install

Linux, x86_64, an NVIDIA RTX 50-series card (tested: 5070 Ti, 16 GB) and 64 GB of RAM: the routed experts and the n-gram table (~40 GB) sit in pinned host memory.

```bash
curl -LsSf https://raw.githubusercontent.com/sorryhyun/easy-qwen4/main/install.sh | sh
cd easy-qwen4
make download    # ~44 GB into models/, composed into models/qwen4-35b-a3b-nvfp4-int8
make launch
```

`install.sh` installs uv and Rust if missing and offers the CUDA 13.2 toolkit installer. It then clones this repo and the SGLang fork ([`sorryhyun/sglang`](https://github.com/sorryhyun/sglang/tree/qwen4-local), branch `qwen4-local`) into `sglang-src/`, and runs `uv sync`. That builds sglang from source and installs torch 2.14.1+cu132 and the comfy-kitchen wheel from the [anima_lora release](https://github.com/sorryhyun/anima_lora/releases/tag/deps-comfy-kitchen-0.2.41-fp32div).

`make download` (`scripts/download.py`) takes the NVFP4 experts, the int8 dense tensors and the int8 `lm_head` from [`sorryhyun/qwen4-35b-a3b-dismembered`](https://huggingface.co/sorryhyun/qwen4-35b-a3b-dismembered). The fp8 n-gram table comes from [`Qwen/Qwen4-35B-A3B-FP8`](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8). `MODELS=DIR` puts them elsewhere; a `local.mk` (untracked) can set `MODELS` or `MODEL` for a checkout.

The first server start JIT-compiles the Marlin MoE kernels for sm_120, which takes about 5 minutes; they are cached in `~/.cache/sglang/jit`. It also writes the 17 GiB repacked expert cache to `~/.cache/sglang/paged_experts`.

## Running

```bash
make launch      # server on :30000 + chat UI on http://127.0.0.1:30080, waits until healthy
make status | logs | stop
make check       # accuracy against the fp32 reference (tests/check_client.py)
make bench       # decode tok/s per context length and batch size (bench_decode.py)
make sweep SWEEP="--each int8ck,nvfp4"   # per-part quantization loss on the GPU, no server (scripts/quant_sweep.py)
make yasumi      # explain-the-comic bench on yasumi/q*.png (comics by @horideiyasumi, see yasumi/README.md)
```

- `make launch MODEL=DIR` serves another variant.
- `ARGS="..."` passes extra `launch_server` flags.
- `serve.sh` reads the environment variables `MEM` (0.8), `CTX` (131072), `REQS` (2 running requests), `PAGED` and `TEXT_ONLY=1`. `TEXT_ONLY=1` drops the vision tower, which frees two resident experts' worth of VRAM.
- The API is at `http://127.0.0.1:30000/v1`.

## Building the weights

`make download` needs none of this. On the development machine everything lives in `data/` (untracked; a symlink to an NVMe disk), and the scripts' default paths are relative to the repo root. A variant folder is mostly symlinks to these parts:

| folder | contents | script |
|---|---|---|
| `Qwen4-35B-A3B/` | bf16 source checkpoint | |
| `Qwen4-35B-A3B-NVFP4-experts/` | routed experts, NVFP4 | upstream `analysis/quant_nvfp4.py` |
| `Qwen4-35B-A3B-PLE-fp8/` | n-gram table, fp8 | `scripts/make_ple.py` |
| `Qwen4-35B-A3B-dense/` | all other tensors, bf16 | `scripts/make_dense.py` |
| `Qwen4-35B-A3B-dense-int8/` | same, with the dense linears int8 and no `lm_head` | `scripts/make_dense_int8.py` |
| `Qwen4-35B-A3B-parts/` | `bf16/`: the dense folder's tensors, one file per part (`proj_gdn`, `proj_attn`, `proj_shared_expert`, `proj_ple`, `lm_head`, `embed_tokens`, `vision`, `layers_rest`, `mtp`); Hub repo `sorryhyun/qwen4-35b-a3b-dismembered`, which also holds `nvfp4-experts/`, `dense-int8/` and `lm-head-int8/` for `make download` | `scripts/make_parts.py` |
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
- `tests/`: unit tests that need no server (`test_int8ck.py`, `test_experts_8bit.py`, `test_paged_stats.py`, `test_embed_lm_head.py`, `test_quant_sweep.py`) and server checks (`check_client.py`, `check_forward.py`).
- `serve.sh`, `Makefile`, `bench_decode.py`.
- `ui.py` + `web/`: the chat UI.
- `runs/`: logs, results, pid files.

Background analysis (in Korean): `data/Qwen4-35B-A3B/analysis.md` and `sglang.md`.
