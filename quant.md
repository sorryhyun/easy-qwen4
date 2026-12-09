# How Qwen4-35B-A3B is quantized here

The 16 GB card holds only part of the model, so each part gets the format that frees the most VRAM for what it costs in quality. Decode is limited by paging routed experts over PCIe, so every byte saved on the GPU goes to keeping more experts resident.

| part | format | lives on | size | made by |
|---|---|---|---|---|
| routed experts (256 per layer, 40 layers + MTP) | NVFP4, weight-only (W4A16) | host, pinned; K per layer cached on GPU | 17.3 GiB | upstream `analysis/quant_nvfp4.py` |
| PLE n-gram table | fp8 e4m3, plain cast | host, pinned | 19.1 GiB | `scripts/make_ple.py` |
| dense linears (GDN, attention, indexer, shared expert, PLE projections) | int8 W8A8, ConvRot | GPU | 3.91 GiB folder (with the small bf16 tensors) | `scripts/make_dense_int8.py` |
| token embedding | bf16, unchanged | host, pinned | 0.95 GiB | `scripts/make_dense.py` |
| `lm_head` | int8 W8A8, ConvRot | GPU | 0.47 GiB | `scripts/make_lm_head_int8.py` |
| hyper-connection mix (`input_mix_weight_down/up`, 81 mixes) | int8 weight-only, per-row scale | GPU | 0.32 GiB | quantized at load (`SGLANG_QWEN4_HC_MIX_INT8`) |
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

### Cost against bf16 experts (2026-12-08, `runs/sweep-experts-1208.json`)

`make sweep SWEEP="--experts bf16 --local-fmts '' --cfg e_jit=experts:jit --cfg e_rtn=experts:nvfp4 --cfg e_srch=experts:nvfp4s"` (145 s). The bf16 experts are the source shards 11-31, downloaded again to `Qwen4-35B-A3B/`; the rest is read from `-dense` and `-PLE-fp8`. Base = bf16 experts, everything else as before.

| experts | KL translate / tag2nl | answer NLL | top-1 agree | router |
|---|---|---|---|---|
| bf16 (base) | 0 | 1.072 / 1.666 | 1 | 1 |
| jit (floor) | 0.037 / 0.019 | 1.072 / 1.673 | 0.951 / 0.942 | 0.927 |
| nvfp4 RTN (served) | 0.102 / 0.052 | 1.130 / 1.669 | 0.918 / 0.904 | 0.895 |
| nvfp4s (block-scale search) | 0.092 / 0.047 | 1.078 / 1.660 | 0.921 / 0.902 | 0.899 |

- NVFP4 experts are the largest measured loss: 2.7x the floor's KL, against the 8-bit dense parts at the floor.
- `nvfp4s` (per 16-block, the e4m3 scale of amax/6 times 0.75-1.1 with the least squared error; same format) cuts weight rel err 0.094 → 0.086 and about 15% of the KL above the floor. The translate NLL gap (+0.058 → +0.006) is within its per-sample noise (max |d| 0.09-0.23).
- ConvRot before nvfp4 does not help (weight rel err 0.0952 vs 0.0940, CPU, layer 0).
- Activation-weighted scale search (`nvfp4a~SRC`: the block error weighted per input channel by each expert's E[r² x²] on the bf16 stream, mixed with the layer mean by n / (n + 32); `runs/sweep-experts-act-1208.json`, 315 s) adds nothing over `nvfp4s`. KL translate / tag2nl: `nvfp4s` 0.092 / 0.047; weighted by translate 0.099 / 0.045, by tag2nl 0.092 / 0.044, by held-out calib (caption text + `*.md`, 16K tokens) 0.097 / 0.043. Even in-sample (translate on translate) is no better, and drift is higher. With diagonal weights only the block scale choice changes (RTN is still the optimal code per element), so there is little to gain; more needs off-diagonal error compensation (GPTQ).

### 8-bit experts instead (2026-12-09, not adopted)

Per-row int8 or fp8 routed experts, to trade NVFP4's loss for size. Not adopted: twice the bytes per expert halves K, and decode is paging-bound.

- **Format** (`scripts/make_experts_8bit.py {int8,fp8}`, 113 s on the GPU): from the bf16 source experts, `X` int8 or float8_e4m3fn `[E, out, in]` and `X_scale` fp32 `[E, out, 1]` (row amax / 127 or / 448). 3.15 MB per expert against NVFP4's 1.77 MB; 30.1 GiB for all 40 layers.
- **Serving**: `make_variant.py --experts8 DIR` sets `int8ck_experts: int8|fp8`, and `int8ck.py` gives FusedMoE `W8A8Int8MoEMethod` / `W8A8FP8MoEMethod`: triton W8A8, per-token dynamic activation scales (paged experts already supports both formats). The triton runner is used whatever `--moe-runner-backend` says.
- **Unit test** (`tests/test_experts_8bit.py`, layer 5, 64 experts, random unit inputs): weight rel err int8 0.008-0.012, fp8 0.026; MoE output vs an fp32 reference on the bf16 weights int8 0.025, fp8 0.060 (bf16 triton 0.004). fp8's error is mostly its activation quantization (0.044 against the dequantized weights). One layer at bs 1 in a graph: bf16 32 us, fp8 27 us, int8 18 us.
- **Server**, int8 (`qwen4-variants/int8e-ple-dense-int8`, defaults `MEM=0.8 CTX=131072 REQS=2`; `runs/bench-int8experts-k49.json`):
  - K = 49 (5.76 GiB) against 89 with NVFP4.
  - Decode bs 1: 67-79 tok/s (hit rate 0.80-0.85, 1.2-1.6 misses per layer per step). bs 2: 67-69 tok/s total (4.1-4.2 misses per layer per step, 15 distinct experts per layer).
  - Host RAM: 59 of 62 GB used after boot (int8 store 30 GiB + PLE 19 GiB). The first boot wrote the expert cache in 13 min, slowed by memory pressure. Later boots take 106 s to `/health` (load_weight 52 s).
  - `make yasumi` 0/4 with the same language mixing as NVFP4 (`runs/yasumi-high-int8experts-1209-1223.json`).
  - `make check` was not run. fp8 was only unit-tested; its bytes, and so its speed, are the same as int8.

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

## Hyper-connection mix: int8 weight-only

- `input_mix_weight_down` [256, 8192] and `input_mix_weight_up` [8192, 256] of each `GatedResidual` (2 per layer + the final mixer, 81) are 98% of `layers_rest`: 0.63 GiB bf16.
- Stored int8 with an fp32 scale per output row (amax / 127), no rotation. `HyperConnectionConfig(mix_int8=True)` builds them int8 (the `nn.Linear` on meta), and the weight's loader quantizes the bf16 checkpoint tensor as it loads. Quantizing after load instead freed nothing: the released bf16 blocks stayed in partly used allocator segments (weights 4.97 GB either way).
- `fused_hc_mix` (the persistent kernel, rows <= 16) reads the int8 weights, converts them to bf16 in registers (exact) and scales each output column; more rows take the torch.compile path on bf16 dequantized weights. On sm_120 nothing else runs the mix.
- On unless `SGLANG_QWEN4_HC_MIX_INT8=0`. The MTP draft keeps bf16 mixes. Unit test `tests/test_hc_mix_int8.py`.
- Unit, layer 10 weights: weight rel err 0.017 (down) / 0.010 (up); mix output vs the bf16 weights 0.009-0.011, kernel error on top of the dequantized weights equal to the bf16 kernel's (0.0018). 81 mixes in a graph: 0.63 ms against 0.66 ms bf16.
- Sweep (`runs/sweep-mix8-1207.json`): KL 0.039 / 0.023 alone (its jitter floor 0.031 / 0.020); serving + mix int8 0.043 / 0.025 against serving 0.042 / 0.024.
- Server (2026-12-07): weights 4.97 -> 4.66 GB, K 85 -> 88 (with 0.14 GB less free at start than the K 85 boot). Decode bs 1 112-133 tok/s, bs 2 196-199 total at ctx 200-1000 (`runs/bench-hcmix8-k88.json`). `make check`: translate 1.120, tag2nl 1.679, route agreement 0.907 / 0.880; greedy decodes identical to the previous default (`runs/nvfp4-ple-dense-int8-hcmix8.jsonl`).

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

## Per-part sweep without the server (`scripts/quant_sweep.py`)

### Method

- The text model runs layer-major on the GPU with transformers 5.26's Qwen4 modules, like upstream `analysis/route.py` on the CPU. Each decoder layer is read from disk once, and every sample of every config goes through it. Each config keeps its own residual stream and is scored against `base`.
- `base` matches serving except for the dense weights, which stay bf16:
  - experts are dequantized from the NVFP4 folder;
  - the PLE table is cast to fp8;
  - attention and KV are bf16 (no fp4 KV);
  - GDN runs through transformers' PyTorch reference path.
- Samples are the 20 text samples of `analysis/out/{translate,tag2nl}.npz` (13.9K tokens), teacher-forced.
- Formats:
  - `int8ck` runs the serving kernel (`comfy_kitchen.int8_linear`, W8A8).
  - Every other format is weight-only quantize-dequantize: `int8`, `fp8` (per-row scale), `nvfp4`, `int{b}g{N}`; the `r` suffix applies the ConvRot rotation first.
  - `jit` is not a quantization: it multiplies each weight by `1 + 2^-8 N(0,1)` (about 1 bf16 ulp), to measure the noise floor.
- Metrics:
  - KL(base ‖ cfg) and top-1 agreement with base's argmax, over the answer tokens;
  - answer NLL change;
  - router top-8 overlap with base;
  - stream drift, ‖h − h_base‖ / ‖h_base‖;
  - a per-module table of output rel err on base's own inputs (one layer, no propagation).
- Cost: 175 s for 25 configs. Unit test: `tests/test_quant_sweep.py`.
  - The test checks that the parts agree with `make_parts.part_of`, that `nvfp4` equals the stored NVFP4 experts, and that `int8ck` gives sglang's int8 and scales.

### Results (2026-12-07, `runs/sweep-parts-1207.json`, `runs/sweep-floor-1207.json`)

Base answer NLL: translate 1.123, tag2nl 1.672 (server, same weights with int8 dense and fp4 KV: 1.09-1.13 / 1.67).

**The stream is chaotic, so the floor comes first.** A 1-ulp jitter on any one part already gives router overlap 0.92, final drift 0.22, KL 0.02-0.04 and translate NLL moves up to 0.18 per sample (0.02 mean). Router overlap and drift saturate at that level for every config, so they rank nothing. KL and top-1 agreement separate formats; NLL changes under about 0.02 are noise.

KL(base ‖ cfg) on the answer tokens, translate / tag2nl (top-1 agreement in brackets for the dense rows):

| part | jit (floor) | int8ck | int8 | fp8 | nvfp4 | nvfp4r | int4g128r | 4-bit saves vs int8 |
|---|---|---|---|---|---|---|---|---|
| dense (4 proj parts) | 0.037 / 0.022 (0.96 / 0.94) | 0.043 / 0.024 (0.95 / 0.94) | 0.044 / 0.028 | 0.048 / 0.031 | 0.130 / 0.122 (0.90 / 0.85) | 0.155 / 0.112 | 0.168 / 0.153 (0.90 / 0.83) | |
| proj_gdn | 0.038 / 0.023 | 0.035 / 0.022 | | | 0.084 / 0.064 | | 0.116 / 0.077 | 420 MiB, 6.7 K |
| proj_attn | | 0.028 / 0.021 | | | 0.081 / 0.077 | | 0.101 / 0.094 | 119 MiB, 1.9 K |
| proj_shared_expert | 0.031 / 0.020 | 0.033 / 0.020 | | | 0.047 / 0.034 | | 0.054 / 0.037 | 52 MiB, 0.8 K |
| proj_ple | | 0.033 / 0.021 | | | 0.041 / 0.023 | | 0.047 / 0.023 | 9 MiB |
| layers_rest (bf16 then; mix now int8) | 0.036 / 0.020 | 0.040 / 0.024 | | | 0.096 / 0.057 | | 0.132 / 0.094 | int8: 0.32 GiB, ~5 K |
| router (bf16 today) | | | | | 0.078 / 0.039 | | 0.079 / 0.046 | 9 MiB |
| lm_head (no propagation) | 0.0001 / 0.0003 | 0.0003 / 0.0007 | | | 0.006 / 0.018 | | 0.009 / 0.029 | 212 MiB, 3.4 K |

- **Every 8-bit format sits on the floor**, on every part: int8ck, weight-only int8 and fp8 alike. The served int8 dense (`serving` = dense + lm_head int8ck: 0.042 / 0.024) is indistinguishable from bf16 rounding noise. That matches the server checks above.
- **`layers_rest` at int8 costs nothing** (its mix weights are int8 since, above). It holds the hyper-connection linears (`input_mix_weight_down/up`, `block_inject_weight`), `in_proj_a/b` and `shared_expert_gate`: 342M parameters, 0.64 GiB on the GPU. int8ck on all of it gives KL 0.040 / 0.024, which is the floor. That is about 0.32 GiB, ~5 more resident experts per layer, and the largest free saving left.
  - Serving it needs more than the regex: sglang fuses the hyper-connection mix into the `hc_mix` persistent kernel (`history.md`, pre-copy), which reads bf16 weights.
- **4 bit**, ranked by KL over floor:
  - shared expert and PLE projections are near the floor, but together they save under 1 K;
  - GDN and attention cost 2-3x the floor (top-1 agreement 0.93 / 0.89 for GDN against 0.95 / 0.94 at the floor). GDN is the only 4-bit part with a large saving (6.7 K);
  - all four parts at 4 bit: 3.5-7x the floor, tag2nl NLL +0.011 (nvfp4) and +0.056 (int4g128r);
  - layers_rest and the router at 4 bit are clearly worse than their 8-bit forms.
- **Rotation does not help nvfp4.** The 16-element block scale already absorbs outliers: `nvfp4r` has the same local error as `nvfp4`. For int4g128 the rotation helps a lot (local rel err 0.105 → 0.078 on GDN), but int4g128r still trails nvfp4.
- **`lm_head` at 4 bit** costs no propagation, but tag2nl NLL rises 0.022 (nvfp4) against 0.0007 for int8: twice what all four dense parts at nvfp4 cost (+0.011), for 3.4 K.
- Local output rel err (mean over layers; full table in the JSON): int8ck 0.009-0.011 on the proj parts, nvfp4 0.064-0.080, int4g128r 0.078-0.099. Attention has the worst single layer (nvfp4 0.32 max).
