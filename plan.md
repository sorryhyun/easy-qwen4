# Qwen4-35B-A3B on SGLang: open problems and next steps (2026-12-07)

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

1. **More resident experts.** Each extra K costs about 66 MB. Try each of these and rerun `bench_decode.py`, checking that decode stays on CUDA graph (capture cap is K // 8):
   - `MEM=0.85`.
   - `--disable-prefill-cuda-graph`: the prefill graphs hold 1.38 GB, about +20 K. Measure what it costs in TTFT.
2. **Boot-to-boot spread of `make check`.** The same weights give translate answer NLL 1.086 on one boot and 1.127 on another, while repeats on one boot agree to ±0.003 (`quant.md`, `lm_head`).
   - Likely explained: the offline sweep shows that a 1-ulp jitter of any one dense part moves translate NLL by 0.02 on average and up to 0.18 per sample, with router overlap 0.92 (`quant.md`, per-part sweep). A different autotuned kernel or graph shape between boots is that kind of change.
   - Judge quality changes by KL against bf16 in `scripts/quant_sweep.py`, not by server NLL differences under about 0.04.
3. **int8 `layers_rest`.** The hyper-connection linears, `in_proj_a/b` and `shared_expert_gate` are bf16 on the GPU (0.64 GiB). int8ck on them is at the sweep's noise floor and frees about 0.32 GiB, ~5 K.
   - Needs the `hc_mix` persistent kernel, which fuses the hyper-connection mix, to take int8 weights, or a measurement of what unfusing costs.
   - 4-bit GDN would free 6.7 K more but costs 2-3x the floor in KL (`quant.md`); decide after the int8 step.
4. **Real routing.** Measure hit rate from SGLang's own generations with `return_routed_experts`. This removes the teacher-forcing caveat in analysis.md.
5. **Captions.** Run the caption samples from analysis.md.
