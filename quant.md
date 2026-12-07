# How Qwen4-35B-A3B is quantized here

The 16 GB card holds only part of the model, so each part gets the format that frees the most VRAM for what it costs in quality. Decode is limited by paging routed experts over PCIe, so every byte saved on the GPU goes to keeping more experts resident.

| part | format | lives on | size | made by |
|---|---|---|---|---|
| routed experts (256 per layer, 40 layers + MTP) | NVFP4, weight-only (W4A16) | host, pinned; K per layer cached on GPU | 17.3 GiB | upstream `analysis/quant_nvfp4.py` |
| PLE n-gram table | fp8 e4m3, plain cast | host, pinned | 19.1 GiB | `scripts/make_ple.py` |
| dense linears (GDN, attention, indexer, shared expert, PLE projections) | int8 W8A8, ConvRot | GPU | 3.91 GiB folder (with the small bf16 tensors) | `scripts/make_dense_int8.py` |
| token embedding | bf16, unchanged | host, pinned | 0.95 GiB | `scripts/make_dense.py` |
| `lm_head` | int8 W8A8, ConvRot | GPU | 0.47 GiB | `scripts/make_lm_head_int8.py` |
| everything else (router, norms, small linears, vision tower, MTP) | bf16, unchanged | GPU | | `scripts/make_dense.py` |
| KV cache | `fp4_e4m3_block16` | GPU | | SGLang's Qwen4 default on Blackwell |

A variant folder (`scripts/make_variant.py`) links these sources together. The default `MODEL`, `qwen4-variants/nvfp4-ple-dense-int8`, uses all of them.

## Routed experts: NVFP4 weight-only

- **Format**, for an expert tensor `X` of shape `[E, out, in]`:
  - `X`: uint8 `[E, out, in/2]`, two E2M1 codes per byte (element 2j in the low nibble).
  - `X_scale`: float8_e4m3fn `[E, out, in/16]`, one scale per 16 consecutive inputs.
  - `X_scale_2`: fp32 `[E]`, a per-expert global scale, `amax / (6 * 448)`.
  - `W = E2M1[code] * X_scale * X_scale_2`.
- **Method**: round to nearest, no calibration and no activation scales. Relative error is 0.094-0.095 for every expert tensor (`Qwen4-35B-A3B-NVFP4-experts/nvfp4_stats.json`).
- **Serving**: the config declares ModelOpt `W4A16_NVFP4`, so SGLang uses `ModelOptNvFp4FusedMoEMethod`. On sm_120 this runs on Marlin (JIT-compiled on first start).
  - The fork's `qwen4_exp.py` attaches the experts folder as a second weight source through `qwen4_experts_path`.
  - It loads the 1D `gate_up_proj_scale_2 [E]` into both w1 and w3.
- **Paging**: experts stay pinned on the host. K experts per layer are cached on the GPU; the rest are paged in on demand.
  - The repacked Marlin layout is kept on disk in `~/.cache/sglang/paged_experts`.
  - That cache is keyed by variant folder, sglang sources and package versions. A new variant, or a torch upgrade, rewrites 17 GiB once.

## PLE n-gram table: fp8 plain cast

- Cast to float8_e4m3fn with no scale. amax is 2.3, well inside the fp8 range.
- Relative error is 0.0268; a per-tensor scale would only bring it to 0.0265.
- Stored without `weight_scale`, so it is bit-identical to the load-time cast of the bf16 shards that the loader also reads.

## Token embedding: pinned host

- `embed_tokens` is read from pinned host memory by the PLE table's gather (`Qwen4ExpPinnedHostEmbedding`): one 4 KB row per token, so a decode step reads a few KB over PCIe and a 2K-token prefill about 8 MB. Values are unchanged.
- On by default; `SGLANG_QWEN4_EMBED_OFFLOAD=0` keeps it on the GPU, and speculative decoding keeps it there too (the MTP draft shares the target's embedding as a device tensor).
- Built on the meta device, so the bf16 table is never allocated on the GPU (+2 MiB measured).

## `lm_head`: int8 ConvRot

- Same format and kernel as the dense linears below, one fp32 scale per vocabulary row. `scripts/make_lm_head_int8.py` writes it to its own folder (`Qwen4-35B-A3B-lm-head-int8`, 0.47 GiB); `make_variant.py --lm-head DIR` maps `lm_head` there and sets `int8ck_lm_head: true`. `make_dense_int8.py` leaves `lm_head` out of the dense folder, so no variant links a second copy of the head.
- The MTP draft shares the target's head, so `int8ck_lm_head` refuses speculative decoding.
- Unit (`tests/test_embed_lm_head.py`): logits vs the bf16 head, rel err 0.012 / top-1 0.969 on gaussian hidden states, 0.0026 / 1.000 on peaked ones.
- Server, with the embedding on the host too (2026-12-07): K 63 → 85. Decode bs 1 109-120 tok/s, bs 2 146-161 total (`runs/bench-lmh8-embhost-k85.json`). The int8 head takes about 0.6 ms/token off the 1.2 ms bf16 GEMV.
- Quality (`make check`, answer NLL against the bf16-head run `runs/nvfp4-ple-dense-int8ck-fp4kv.jsonl`, 1.102 translate / 1.669 tag2nl): translate 1.127 and 1.125 (two runs on one boot), 1.086 (another boot); tag2nl 1.671, 1.674, 1.677. Top-1 and router agreement unchanged.
  - Repeats on one boot move the mean ±0.003, but translate moves about 0.04 between boots of the same weights, so the int8 head's cost is inside that spread. Runs: `runs/nvfp4-ple-dense-int8-lmh8-fp4kv{,-r2}.jsonl`, `runs/nvfp4-ple-dense-int8-default-1207.jsonl`.
- The default variant `nvfp4-ple-dense-int8` carries it since 2026-12-07; the dense-int8 folder has no `lm_head` of its own.

## Dense linears: int8 ConvRot (`int8ck_nvfp4`)

### What and why

At bf16 the dense targets are 2.69 GiB on the GPU. int8 halves that, and the freed VRAM went to resident experts: weights 8.36 → 6.81 GB, K 31 → 56 per layer at `--mem 0.7`.

| module (SGLang name) | checkpoint tensors | shape [N, K] |
|---|---|---|
| `linear_attn.in_proj_qkvz` (30 GDN layers) | `in_proj_qkv` + `in_proj_z` | [8192, 2048] + [4096, 2048] |
| `linear_attn.out_proj` | `out_proj` | [2048, 4096] |
| `self_attn.qkv_proj` (10 attention layers) | `q_proj` + `k_proj` + `v_proj` | [8192, 2048] + 2 x [512, 2048] |
| `self_attn.o_proj` | `o_proj` | [2048, 4096] |
| `self_attn.indexer.index_qk_proj` | same | [640, 2048] |
| `mlp.shared_expert.gate_up_proj` (40 layers) | `gate_proj` + `up_proj` | 2 x [512, 2048] |
| `mlp.shared_expert.down_proj` | same | [2048, 512] |
| `ple.key_proj`, `ple.value_proj` (1 PLE layer) | same | [8192, 2048], [2048, 2048] |

- That is 262 checkpoint tensors. Every K is a multiple of 256.
- Left bf16 on purpose:
  - `in_proj_a` / `in_proj_b` (N = 32), the router and `shared_expert_gate`.
  - Hyper-connection linears, norms, conv1d, embeddings and `lm_head`.
  - The vision tower and MTP.
- The target list is one regex in `sglang-src/python/sglang/srt/layers/quantization/int8ck.py` (`is_int8_target`). `scripts/make_dense_int8.py` maps checkpoint names to SGLang module names and asks the same function, so the checkpoint and the loader cannot disagree.

### Format

- Each weight `[N, K]` is rotated per 256-column group along K by comfy-kitchen's Hadamard: `comfy_kitchen.backends.eager.quantization.rotate_int8_convrot_weight(w.float(), 256)`.
  - This is the matrix the kernel uses for the activations.
  - A standard Sylvester Hadamard does not match it: the output came out uncorrelated (rel err about 1.41).
- `weight_scale` is fp32 `[N, 1]`, `amax(row) / 127`.
- `weight` is int8 `[N, K]`, `round(w_rot / scale)` clamped to [-128, 127].
- Rows are quantized independently, so quantizing `q`, `k`, `v` separately and merging them equals quantizing `qkv_proj`. The only difference is fp32 rounding: the rotation matmul rounds slightly differently by shape, about 1 ulp on a few scales and no int8 flips measured.

### Kernel

- `comfy_kitchen.int8_linear(x, weight, weight_scale, convrot=True, convrot_groupsize=256)`, from comfy-kitchen 0.2.41+fp32div (the abi3 wheel anima uses, for torch 2.14.1+cu132).
- Activations are rotated and quantized to int8 per token inside the kernel. The fp32div build divides activations in fp32.
- M = 1 runs a GEMV; larger M runs CUTLASS.
- It captures and replays in CUDA graphs: decode full graph and breakable prefill graph.
- SGLang's own `w8a8_int8` was not an option: its AOT `int8_scaled_mm` has no sm_120 path.

### SGLang integration

- `Int8CkNvFp4Config(ModelOptFp4Config)`, registered as `int8ck_nvfp4`:
  - target `LinearBase` modules go to `CkInt8LinearMethod`;
  - everything else resolves exactly as in ModelOpt NVFP4, so experts stay W4A16 on Marlin.
- Two ways to load:
  - **Serialized** (default variant `nvfp4-ple-dense-int8`): `config.json` has `quant_method: int8ck_nvfp4` and `int8ck_serialized: true`.
    - The method claims the checkpoint by itself, with no flag.
    - `weight` and `weight_scale` are read as stored, and split by the merged and GDN packed loaders like any row-sharded tensor.
  - **At load**: `--quantization int8ck_nvfp4` on the bf16 variant `nvfp4-ple-dense`.
    - The targets load as bf16 and are quantized in `process_weights_after_loading`.
- Traps handled:
  - **ModelOpt claims the checkpoint.** SGLang rewrites a `modelopt` config to `modelopt_fp4`, and the ModelOpt override then wins over the CLI flag. `base_config.py` exempts `int8ck_nvfp4` the same way it exempts `nvfp4_online`, and `model_config.py` lists it as compatible with `modelopt` / `modelopt_fp4`.
  - **Silent cast.** `copy_` would cast a bf16 tensor into an int8 param without complaint. The serialized loader rejects any tensor whose dtype is not int8.
- Files changed in `sglang-src`:
  - `layers/quantization/int8ck.py` (new)
  - `layers/quantization/__init__.py`
  - `layers/quantization/base_config.py`
  - `arg_groups/choices.py`
  - `configs/model_config.py`

### Verification

- **Unit** (`tests/test_int8ck.py`, no server):
  - Real weights, int8 vs bf16 output relative error: 0.011-0.015 per layer; bf16 alone gives 0.002. Outlier-channel activations are no worse, thanks to the rotation.
  - Whole shared-expert MLP: 0.018.
  - CUDA graph replay equals eager.
  - Serialized shards land on exactly the right rows.
- **Server, 20 samples** (`tests/check_client.py`), per-sample difference against bf16 dense with the same fp4 KV:

  | task | NLL | top-1 | router agreement |
  |---|---|---|---|
  | translate (12) | -0.008 mean, one sample 0.16 | -0.009 | +0.000 |
  | tag2nl (8) | +0.001 mean, max 0.019 | +0.002 | -0.001 |

  Run-to-run noise of the bf16 setup was up to 0.099 per sample, so the means are within noise. The one 0.16 sample is the largest deviation seen.
- **Decode** (`bench_decode.py`, fp4 KV, `--mem 0.7`, multimodal; tok/s total, bs-1 hit rate):

  | ctx | bs 1, bf16 → int8 | bs 2, bf16 → int8 | bs 4, bf16 → int8 | bs-1 hit, bf16 → int8 |
  |---:|---:|---:|---:|---:|
  | 200 | 58.3 → 93.6 | 56.0 → 108.3 | 79.8 → 118.8 | 0.79 → 0.92 |
  | 1000 | 65.1 → 97.4 | 73.9 → 144.2 | 80.9 → 102.6 | 0.83 → 0.92 |
  | 3600 | 60.7 → 85.6 | 77.7 → 107.2 | 65.2 → 94.6 | 0.80 → 0.89 |

  The bf16 rows are K=33 from the earlier cu130 run; int8 is K=56. Full tables: `runs/bench-fp4kv-mem0.7-stats.json`, `runs/bench-int8ck-fp4kv-mem0.7.json`.
- These server numbers come from at-load quantization of the bf16 variant. The stored folder loads the same int8 values, up to the 1-ulp scale differences above.
