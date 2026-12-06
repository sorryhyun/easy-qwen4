# Qwen4-35B-A3B on SGLang: open problems and next steps (2026-12-06)

What exists and how to run it: `README.md`. Quantization and its measurements: `quant.md`. Upstream notes: `data/Qwen4-35B-A3B/{analysis,sglang}.md`.

## Open problems

1. **Router agreement is lower on long prompts.** tag2nl gets 0.881 against 0.909 for translate. It is not the KV dtype or the int8 dense.
   - Next suspects: QSA sparse attention past the indexer budget, and GDN state precision.
   - Compare per-layer agreement by token position.
2. **Start is I/O-bound.** load_weight reads about 42 GB from SATA at about 560 MB/s. 36 GB of RAM is pinned, so the page cache cannot keep it, and the expert disk cache did not help.
   - Options: NVMe (`data`, 39 GB free) for PLE + the expert cache.
   - Or `--ple-offload-backend file`: mmap the fp8 table instead of loading 19 GB. Needs HMM or `SGLANG_QWEN4_PLE_FILE_SKIP_DEVICE_CHECK`.
3. **Image prefill runs eager.** `prefill_cuda_graph_runner.py:1497` keeps any batch with image inputs off the breakable prefill graph for Qwen4. The commit that added it (`8ff02f5820`) enabled the graph for text-only Qwen4 only.
   - Decode is unaffected.
   - The TTFT cost of an image prompt is not measured.
4. **Batch 4 is still paging-bound.** Hit rate is 0.68-0.75 at bs 4, against 0.89-0.92 at bs 1.

## Next

1. **First start of the stored-int8 variant** (`nvfp4-ple-dense-int8`, now the default `MODEL`).
   - It writes its own 17 GiB expert cache once.
   - Check that it loads with no `--quantization` flag, K = 56, and `make check` / `make bench` match the at-load int8 numbers in `quant.md`.
   - If the bf16 variant is no longer needed, delete its cache entry (`~/.cache/sglang/paged_experts/nvfp4-ple-dense-97d5b2f4-*`, 17 GiB).
2. **More resident experts.** Each extra K costs about 66 MB. Try each of these and rerun `bench_decode.py`, checking that decode stays on CUDA graph (capture cap is K // 8):
   - `MEM=0.85`.
   - `--disable-prefill-cuda-graph`: the prefill graphs hold 1.38 GB, about +20 K. Measure what it costs in TTFT.
3. **`lm_head` int8.** 0.95 GiB at bf16. Same ConvRot path; needs its own quality check, since logits error lands directly on NLL / top-1.
4. **Real routing.** Measure hit rate from SGLang's own generations with `return_routed_experts`. This removes the teacher-forcing caveat in analysis.md.
5. **Captions.** Run the caption samples from analysis.md.
6. **Commit.** `sglang-src` has uncommitted changes on `qwen4-local`:
   - `models/qwen4_exp.py`
   - `layers/moe/paged_experts/{executor,residency,stats}.py`
   - `layers/quantization/{int8ck,__init__,base_config}.py`
   - `arg_groups/choices.py`
   - `configs/model_config.py`
