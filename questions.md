# Open questions

Questions raised on 2026-12-08, read from the code, nothing measured.

## 1. Can the QSA full-attention layers run on our sm_120 FlashAttention 2 build?

The build is `~/anima/flash-attention-fp16`: fp16 input, fp16 accumulation, the wheel anima_lora pins.

How attention runs now (sm_120, `serve.sh` defaults):

- The log line "Attention backend not specified. Use flashinfer backend by default" is the generic default. Qwen4 wraps it as the hybrid linear attention backend: 30 GDN layers on `GDNAttnBackend`, and 10 QSA full-attention layers on `QwenSparseAttnBackend` (`sglang-src/python/sglang/srt/layers/attention/qwen_sparse_attn_backend.py`).
- Decode: Triton kernels gather the indexer's top-k blocks of fp4 KV into a bf16 scratch, then FlashInfer `trtllm_batch_decode_with_kv_cache` runs bf16 attention on it.
- Prefill: Triton sparse GQA kernels (`qsa/sparse_attn.py`, `sparse_gqa_fwd_interface_triton*`) read the KV by index.
- An FA2 fallback exists: `_resolve_default_flash_attn_varlen_func()` imports `flash_attn.flash_attn_varlen_func`. It is used only when the trtllm decode is unavailable, and sm_120 is allowed onto the trtllm decode (`_resolve_trtllm_sparse_decode`). `flash_attn` is not installed in this venv.

Why the gain is likely small:

- Decode is paging-bound (`CLAUDE.md`). Attention is 10 of 40 layers and reads only the sparse top-k KV.
- fp16 accumulation pays off where attention is compute-bound, as in Anima training. Decode at batch 1–4 has one query row per request and is memory-bound.
- Prefill is the only candidate (TTFT 54 s at 128K). The current kernels gather KV by index, so FA2 would need a gather into varlen first, as the decode fallback does. Two things to check there: does our wheel ship `flash_attn_varlen_func`, and do Qwen4's q/k stay inside fp16 range (Anima block 25 carries logits near 2 400).

First step if picked up: profile the share of QSA attention in prefill and decode time.

Checked 2026-12-08: the wheel (`flash_attn-2.8.3+sm120.261205`, in anima_lora's venv) ships `flash_attn_varlen_func` (`varlen_fwd`/`varlen_bwd` registered in the .so), and it runs Qwen4's QSA shape on sm_120: head dim 256, 16 q / 2 kv heads, causal, varlen. Relative L2 against fp32 SDPA is 2.1e-3 in bf16 and 2.7e-4 in fp16 inputs, rounding level for each. But varlen runs stock FA2 kernels: the fp16-accumulation forward is wired into `mha_fwd` only and is gated to head dim 128, non-causal, no GQA (`patches/fwd_fp16acc.patch`), and QSA fails all three. So the wheel would give sglang a working FA2 fallback, not fp16 accumulation. The abi3 wheel fits this venv (torch 2.14.1+cu132, Python 3.12).

Porting the fp16 forward to QSA's shape looks like a patch, not a rewrite (read only, not built). The fp16 work sits in `if constexpr` branches of the stock `flash_fwd_kernel` (`compute_attn_1rowblock`). That kernel already handles causal masking, GQA (`h_h_k_ratio`) and varlen (`BlockInfo` over `cu_seqlens`). The limits come from the gate in `mha_fwd` and from `run_flash_fwd_fp16acc`, which hard-codes `Is_causal=false` and one `<128, 128, 32, 4>` traits. Needed: a `BOOL_SWITCH` on causal in the launcher, a hdim-256 instantiation (`<256, 64, 32|64, 4>`, the same 128 fp32 `acc_o` registers per thread as the 128 tile), the gate and the fp16 cast copied into `mha_varlen_fwd`, and the GQA condition dropped (it matters only in the backward). `gemm_halves` (fp16 QKᵀ in two halves) is generic in its K steps, so at 256 each half sums 128 dims. That doubles the fp16 summation length; four quarters would keep it at 64.

## 2. Can the fp4 KV cache be decoded natively, without the bf16 gather, on sm_120?

Resolved 2026-12-08: yes, but it is not worth wiring in (~0.25% of a decode token). Details in `history.md` ("QSA fp4 KV decode on sm_120"); test `tests/test_qsa_fp4_xqa.py`.
