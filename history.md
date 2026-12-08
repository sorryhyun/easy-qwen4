# History

Older measurements and notes, moved out of `README.md` and `CLAUDE.md` on 2026-12-08. Numbers are as measured then; settings have changed since (e.g. `MEM` default 0.7 -> 0.8 on 2026-12-08: K 88 -> 110 at 8K context, 4 requests, 1.37 GB free after boot).

## Boot and build timings (as of 2026-12-08)

- First Marlin start JIT-compiles for ~5 min (ptxas sm_120f), then it is cached in `~/.cache/sglang/jit`.
- A normal boot is ~68 s: load_weight ~25 s (PLE + dense shards ~14 s, expert cache read-ahead ~9 s), prefill graph capture ~18 s. Was ~130 s before the NVMe move, 87 s with `SGLANG_PAGED_EXPERTS_TRUST_CACHE=1`, 68 s with huge-page host pinning and the threaded expert-cache read-ahead.
- An edit to a file in the expert cache's key repacks the cache on the next boot (load_weight ~65 s).
- `SGLANG_PAGED_EXPERTS_TRUST_CACHE=1` saves ~8 s of load. Huge-page pinning (`thp_host.py`) runs ~11 GB/s against ~2 GB/s for `cudaHostAlloc`.
- `uv sync` rebuild of sglang: ~6.5 min. `make sweep`: ~3 min for 25 configs over 20 text samples.

## Results (MEM 0.7, through 2026-12-07)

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

