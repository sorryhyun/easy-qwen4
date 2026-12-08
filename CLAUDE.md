# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

# qwen4: Qwen4-35B-A3B on SGLang (RTX 5070 Ti, sm_120)

Project overview, setup and results: `README.md`. How each part is quantized and measured: `quant.md`. Upstream notes: `data/Qwen4-35B-A3B/{analysis,sglang}.md`.

## Working rules

- **Test before any slow run.** A change that a server boot or long run depends on (sglang-src patches, loaders, check/bench scripts) gets a standalone test first: a mock server, a small GPU unit test under `tests/` (e.g. CUDA-graph capture/replay of new ops, as in `tests/test_paged_stats.py`), or a dry-run. Only then the 2-4 min server boot.
- **Keep the server up; iterate over HTTP.** Start it with `make launch` (multimodal by default; `make stop`, `make status`) and run `tests/check_client.py` / `bench_decode.py` against it, so a bug in test code never costs a reload.
- **Answer only what was asked, briefly, then keep working.** No tables of alternatives or "shall I proceed?" unless genuinely blocked.
- **Wait on PIDs, not `pgrep -f`.** A `while/until pgrep -f ...` loop matches its own shell and never ends; `.claude/hooks/no-pgrep-f-loop.sh` blocks it. Use `while kill -0 "$PID"` (PID from `runs/server.pid`).
- **sglang-src code**: never read GPU tensors from a background thread in the server process; a device sync there invalidates a concurrent CUDA graph capture.

## Commands

Everything runs through `.venv/bin/python`; no venv activation needed.

- `make launch` (server + chat UI, waits for `/health`), `make stop | status | logs`. Extra server args: `make launch ARGS="--kv-cache-dtype bfloat16"`; `serve.sh` env `MEM` (0.7), `CTX` (8192), `PAGED` (`auto` | K | `0` = off), `PORT`, `TEXT_ONLY=1` also pass through. Default `MODEL` is `data/qwen4-variants/nvfp4-ple-dense-int8` (int8 dense, see `quant.md`).
- `make check`: `tests/check_client.py OUT.jsonl [--limit N] [--skip-decode | --decode-only]` against the running server (router agreement vs fp32 reference, NLL/ppl/top-1, greedy decode). Resumable JSONL.
- `make bench`: `bench_decode.py [--ctx 200,1000,3600] [--bs 1,2,4] [--n 256] [--out J]`, decode tok/s excluding prefill, plus paged-expert hit/miss deltas.
- `make yasumi`: `scripts/yasumi_bench.py`, explain-the-comic bench on `yasumi/q*.png` at reasoning effort high (thinking-mode sampling), printing each answer under its key from `yasumi/answer.md`; graded by reading. `--show J` reprints a saved run.
- `make sweep SWEEP="--each int8ck,nvfp4 --cfg NAME=PART[@LAYERS]:FMT"`: `scripts/quant_sweep.py`, per-part quantization loss of the dense weights on the GPU without the server (layer-major transformers forward; answer NLL / KL / router agreement vs bf16 dense, plus a per-module output-error table). Needs the GPU free (`make stop`); ~3 min for 25 configs over all 20 text samples, `jit` format = 1-ulp noise floor, `--limit 1 --layers 2` to smoke-test. Uses transformers 5.26 (Qwen4 modules), overridden in `pyproject.toml` over sglang's 5.19 pin.
- Single unit test (no server, seconds): `.venv/bin/python tests/test_paged_stats.py`. Tests are standalone scripts, not pytest.
- `tests/check_forward.py MODEL_DIR OUT.json` builds its own engine (slow; not for the HTTP loop).
- The venv is declared in `pyproject.toml` / `uv.lock` (torch 2.14.1+cu132). Rebuild sglang after Rust/packaging changes (Python edits need only a server restart): `source ~/.cargo/env; uv sync` (~6.5 min).
- int8 dense linears: `make launch MODEL=data/qwen4-variants/nvfp4-ple-dense-int8` (stored int8, selected by its config), or `make launch ARGS="--quantization int8ck_nvfp4"` on the bf16 variant (quantized at load). Unit test `.venv/bin/python tests/test_int8ck.py`; int8 dense folder from `scripts/make_dense_int8.py`.
- First Marlin start JIT-compiles for ~5 min (ptxas sm_120f), then it is cached; a normal boot is ~68 s (load_weight ~25 s: PLE + dense shards ~14 s, expert cache read-ahead ~9 s; prefill graph capture ~18 s). An edit to a file in the expert cache's key (`paged_experts/{formats,method,runners,store,expert_cache}.py`, the Marlin sources) repacks the cache on the next boot (load_weight ~65 s).

## Architecture

- **Weights are composed, not converted in place.** A variant folder (`scripts/make_variant.py OUT --nvfp4-experts --ple DIR --dense DIR`) symlinks three sources on `data/` (NVMe): NVFP4 routed experts, the fp8 PLE n-gram table (`make_ple.py`), and bf16 everything-else (`make_dense.py`). The config's `qwen4_experts_path` points at the experts folder.
- **Fork changes** (`sglang-src`, branch `qwen4-local`): `srt/models/qwen4_exp.py` attaches `qwen4_experts_path` as a secondary weight source (tensor names prefixed `__qwen4_experts__.`) and skips the source's bf16 fused experts; `srt/layers/moe/paged_experts/{executor,residency,stats}.py` add the decode hit/miss counters; `.../paged_experts/precopy.py` turns pre-copy off unless `SGLANG_PAGED_EXPERTS_PRECOPY=1` (it slows decode on Qwen4, README Results); `qwen4_exp.py` keeps `embed_tokens` in pinned host memory (`SGLANG_QWEN4_EMBED_OFFLOAD=0` to keep it on the GPU), and `int8ck_lm_head` in a variant's quant config makes `lm_head` int8 (`quant.md`); `layers/hyperconnection.py` + `kernels/ops/gemm/hc_mix.py` store the hyper-connection mix weights int8 per row, quantized at load (`SGLANG_QWEN4_HC_MIX_INT8=0` for bf16); `srt/layers/quantization/int8ck.py` (+ registrations in `quantization/__init__.py`, `arg_groups/choices.py`, `configs/model_config.py`, `quantization/base_config.py`) adds `int8ck_nvfp4`: ModelOpt NVFP4 experts plus comfy-kitchen ConvRot int8 dense linears, quantized at load. `.../paged_experts/expert_cache.py` restores the expert cache without its per-layer byte check (re-run repack of sampled experts) when `SGLANG_PAGED_EXPERTS_TRUST_CACHE=1`, which `serve.sh` sets (~8 s of load; test `tests/test_trust_cache.py`); with it, `.../paged_experts/prefetch.py` reads every layer's entry ahead on one thread (after evicting the variant folder's shards from the page cache) and each layer only registers it. `srt/utils/thp_host.py` pins host memory on transparent huge pages (~11 GB/s against ~2 GB/s for `cudaHostAlloc`), used by the PLE table (`qwen4_exp_ple_table.py`) and the paged-expert store (`store.py`); `SGLANG_THP_HOST_ALLOC=0` turns both back (test `tests/test_thp_host.py`).
- **Paged experts**: K of 256 experts per layer are resident on GPU, the rest pinned on host; the repacked cache lives in `~/.cache/sglang/paged_experts` (symlink to `secondary/Qwen4-35B-A3B-NVFP4-paged`), keyed by variant folder name, the real paths, sizes and mtimes of its weight files, and sglang source hashes, so editing those sources or moving the weights triggers a repack. Decode is paging-bound, so VRAM freed for more resident K is the main speed lever.
- **Stats path**: `serve.sh` sets `SGLANG_PAGED_EXPERTS_STATS=runs/paged-stats.json`; counters accumulate on device inside the decode CUDA graph and are written only from eager (prefill) steps, so `bench_decode.py` sends a probe prefill to flush them.
- **Reference data**: checks compare against the fp32 CPU run in `data/Qwen4-35B-A3B/analysis/out/*.npz` (token ids, roles, router top-8 per layer).
- `ui.py` + `web/`: chat UI on http://127.0.0.1:30080, proxies `/v1` to the server on :30000. `runs/` holds logs (`server-<variant>.log`), JSON results and pid files.
