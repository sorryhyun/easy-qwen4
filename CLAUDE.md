# CLAUDE.md

# qwen4: Qwen4-35B-A3B on SGLang (RTX 5070 Ti, sm_120)

Overview and setup: `README.md`. How each part is quantized and measured: `quant.md`. Past measurements and timings: `history.md`. Upstream notes: `data/Qwen4-35B-A3B/{analysis,sglang}.md`. `data/` is an untracked symlink to the weights disk; the scripts' default paths are relative to it, so run them from the repo root. This machine's details are in `CLAUDE.local.md` (untracked).

## Working rules

- **Test before any slow run.** A change that a server boot or long run depends on (sglang-src patches, loaders, check/bench scripts) gets a standalone test first: a mock server, a small GPU unit test under `tests/` (e.g. CUDA-graph capture/replay of new ops, as in `tests/test_paged_stats.py`), or a dry-run. Only then the server boot.
- **Keep the server up; iterate over HTTP.** Start it with `make launch` and run `tests/check_client.py` / `bench_decode.py` against it, so a bug in test code never costs a reload.
- **Answer only what was asked, briefly, then keep working.** No tables of alternatives or "shall I proceed?" unless genuinely blocked.
- **Wait on PIDs, not `pgrep -f`.** A `while/until pgrep -f ...` loop matches its own shell and never ends; `.claude/hooks/no-pgrep-f-loop.sh` blocks it. Use `while kill -0 "$PID"` (PID from `runs/server.pid`).
- **sglang-src code**: never read GPU tensors from a background thread in the server process; a device sync there invalidates a concurrent CUDA graph capture.

## Commands

Everything runs through `.venv/bin/python`; no venv activation needed.

- `make launch` (server + chat UI, multimodal, waits for `/health`), `make stop | status | logs`. `MODEL=DIR` serves another variant (default `models/qwen4-35b-a3b-nvfp4-int8` from `make download`; an untracked `local.mk` may set another); `ARGS="..."` adds `launch_server` flags; `serve.sh` env `MEM` (0.8), `CTX` (131072), `REQS` (2), `PAGED` (`auto` | K | `0` = off), `PORT`, `TEXT_ONLY=1`.
- `make check`: `tests/check_client.py OUT.jsonl [--limit N] [--skip-decode | --decode-only]` against the running server (router agreement vs fp32 reference, NLL/ppl/top-1, greedy decode). Resumable JSONL.
- `make bench`: `bench_decode.py [--ctx 200,1000,3600] [--bs 1,2] [--n 256] [--out J]`, decode tok/s excluding prefill, plus paged-expert hit/miss deltas.
- `make yasumi`: `scripts/yasumi_bench.py`, explain-the-comic bench on `yasumi/q*.png` at reasoning effort high, printing each answer under its key from `yasumi/answer.md`; graded by reading. `--show J` reprints a saved run.
- `make sweep SWEEP="--each int8ck,nvfp4 --cfg NAME=PART[@LAYERS]:FMT"`: `scripts/quant_sweep.py`, per-part quantization loss of the dense weights without the server (answer NLL / KL / router agreement vs bf16 dense, per-module output error). Needs the GPU free (`make stop`); `jit` format = 1-ulp noise floor; `--limit 1 --layers 2` to smoke-test. Uses transformers 5.26 (Qwen4 modules), overridden in `pyproject.toml` over sglang's pin.
- Unit tests are standalone scripts, not pytest, and need no server: `.venv/bin/python tests/test_paged_stats.py`.
- `tests/check_forward.py MODEL_DIR OUT.json` builds its own engine (slow; not for the HTTP loop).
- Rebuild sglang after Rust/packaging changes (Python edits need only a server restart): `source ~/.cargo/env; uv sync`.
- The first Marlin start JIT-compiles (several minutes), then it is cached. Editing a file in the expert cache's key (`paged_experts/{formats,method,runners,store,expert_cache}.py`, the Marlin sources) repacks the cache on the next boot.

## Architecture

- **Weights are composed, not converted in place.** A variant folder (`scripts/make_variant.py OUT --nvfp4-experts --ple DIR --dense DIR`) symlinks sources in `data/`: NVFP4 routed experts, the fp8 PLE n-gram table (`make_ple.py`), and the dense rest (`make_dense.py`, int8 via `make_dense_int8.py`). The config's `qwen4_experts_path` points at the experts folder.
- **Paged experts**: K of 256 experts per layer are resident on GPU, the rest pinned on host; auto K takes the static budget (`MEM`) the KV cache leaves. The repacked cache lives in `~/.cache/sglang/paged_experts`, keyed by variant name, its weight files' real paths, sizes and mtimes, and sglang source hashes. Decode is paging-bound, so VRAM freed for more resident K is the main speed lever.
- **Fork changes** (`sglang-src`, branch `qwen4-local`):
  - `srt/models/qwen4_exp.py`: loads experts from `qwen4_experts_path` (names prefixed `__qwen4_experts__.`); `embed_tokens` in pinned host memory; `int8ck_lm_head` in the quant config makes `lm_head` int8.
  - `srt/layers/quantization/int8ck.py`: `int8ck_nvfp4` = ModelOpt NVFP4 experts + comfy-kitchen ConvRot int8 dense linears; `int8ck_experts: int8|fp8` serves 8-bit per-row experts on triton W8A8 instead (slower, see `quant.md`).
  - `layers/hyperconnection.py` + `kernels/ops/gemm/hc_mix.py`: hyper-connection mix weights int8 per row, quantized at load.
  - `srt/layers/moe/paged_experts/`: decode hit/miss counters (`executor,residency,stats`); pre-copy off (`precopy.py`); trusted expert cache without the byte check (`expert_cache.py`) read ahead on one thread (`prefetch.py`).
  - `srt/utils/thp_host.py`: pinned host memory on transparent huge pages (PLE table, expert store).
  - Env switches back to upstream behavior: `SGLANG_QWEN4_EMBED_OFFLOAD=0`, `SGLANG_QWEN4_HC_MIX_INT8=0`, `SGLANG_PAGED_EXPERTS_PRECOPY=1`, `SGLANG_PAGED_EXPERTS_TRUST_CACHE=0` (`serve.sh` sets 1), `SGLANG_THP_HOST_ALLOC=0`.
- **Stats path**: `serve.sh` sets `SGLANG_PAGED_EXPERTS_STATS=runs/paged-stats.json`; counters accumulate on device inside the decode CUDA graph and are written only from eager (prefill) steps, so `bench_decode.py` sends a probe prefill to flush them.
- **Reference data**: checks compare against the fp32 CPU run in `data/Qwen4-35B-A3B/analysis/out/*.npz` (token ids, roles, router top-8 per layer).
- `ui.py` + `web/`: chat UI on http://127.0.0.1:30080, proxies `/v1` to the server on :30000. `runs/` holds logs (`server-<variant>.log`), JSON results and pid files.
