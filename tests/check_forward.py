"""Teacher-forced forward check of a Qwen4 variant in SGLang against analysis/route.py.

route.py ran the bf16 checkpoint in fp32 on CPU and saved, per sample, the token ids, the role of
each token (0 prompt, 1 image, 2 answer) and the router top-8 per layer, [40, T, 8]. This script
feeds the same ids to an SGLang engine (prefill only, plus one decode token), and reports:
  - routing agreement per layer: mean |SGLang top-8 ∩ reference top-8| / 8 over all tokens
  - answer-token NLL / ppl / top-1 from the input logprobs (meaningful only for the full model)
Then it greedily decodes from one long prompt (> indexer budget) to exercise sparse QSA decode.

  .venv/bin/python tests/check_forward.py MODEL_DIR OUT.json [--tasks translate,tag2nl] [--paged K] ...
"""

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import pybase64

REF = Path("data/Qwen4-35B-A3B/analysis/out")
TOK = "data/Qwen4-35B-A3B/tokenizer-compat"
CHUNK = 256
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")


def load_ref(tasks):
    out = []
    for task in tasks:
        d = np.load(REF / f"{task}.npz")
        for i, sid in enumerate(d["ids"]):
            out.append({"task": task, "id": str(sid), "tok": d[f"tok_{i}"].tolist(),
                        "role": d[f"role_{i}"], "route": d[f"route_{i}"]})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("out", type=Path)
    ap.add_argument("--tasks", default="translate,tag2nl")
    ap.add_argument("--limit", type=int, default=0, help="samples per task (0 = all)")
    ap.add_argument("--paged", default="", help="enable paged experts with this many resident (or 'auto')")
    ap.add_argument("--moe-runner", default="auto")
    ap.add_argument("--mem", type=float, default=0.70)
    ap.add_argument("--ctx", type=int, default=8192)
    ap.add_argument("--no-graph", action="store_true")
    ap.add_argument("--decode-tokens", type=int, default=48)
    ap.add_argument("--extra", default="{}", help="JSON of extra Engine kwargs")
    a = ap.parse_args()

    import sglang as sgl

    n_layers = json.loads((Path(a.model) / "config.json").read_text())["text_config"]["num_hidden_layers"]

    kw = dict(
        model_path=a.model,
        tokenizer_path=TOK,
        context_length=a.ctx,
        mem_fraction_static=a.mem,
        max_running_requests=4,
        enable_return_routed_experts=True,
        disable_multimodal=True,
        disable_radix_cache=True,
        disable_cuda_graph=a.no_graph,
        cuda_graph_max_bs_decode=4,
        moe_runner_backend=a.moe_runner,
        log_level="info",
    )
    if a.paged:
        kw.update(enable_paged_experts=True, disable_shared_experts_fusion=True)
        if a.paged != "auto":
            kw["paged_experts_num_resident"] = int(a.paged)
    kw.update(json.loads(a.extra))
    t0 = time.time()
    eng = sgl.Engine(**kw)
    t_load = time.time() - t0
    print(f"engine up in {t_load:.0f}s", flush=True)

    samples = []
    for task in a.tasks.split(","):
        rs = load_ref([task])
        samples += rs[: a.limit] if a.limit else rs

    results = []
    for s in samples:
        t1 = time.time()
        ans = np.nonzero(s["role"] == 2)[0]
        T = len(s["tok"])
        # routing: one full prefill, logprobs only for the last token
        o = eng.generate(input_ids=s["tok"], sampling_params={"max_new_tokens": 1, "temperature": 0.0},
                         return_logprob=True, logprob_start_len=T - 1, return_routed_experts=True)
        dt = time.time() - t1
        m = o["meta_info"]
        # logprobs: full-vocab fp32 logits per position are 1 MB, so ask in windows of CHUNK
        # answer tokens; window [p0, p1) is a fresh prefill of tok[:p1] with logprob_start_len p0
        lp, top = {}, {}
        for p0 in range(int(ans[0]), int(ans[-1]) + 1, CHUNK):
            p1 = min(p0 + CHUNK, T)
            ow = eng.generate(input_ids=s["tok"][:p1],
                              sampling_params={"max_new_tokens": 1, "temperature": 0.0},
                              return_logprob=True, logprob_start_len=p0, top_logprobs_num=1)
            mw = ow["meta_info"]
            for i, (x, t) in enumerate(zip(mw["input_token_logprobs"], mw["input_top_logprobs"])):
                lp[p0 + i], top[p0 + i] = x, t
        L_ref = s["route"].shape[0]
        # (tokens, layers, 8), tokens = [0, seqlen - 1)
        re = np.frombuffer(pybase64.b64decode(m["routed_experts"]), dtype=np.int32)
        L = n_layers
        re = re.reshape(-1, L, 8)
        n = min(T, re.shape[0])
        agree = []
        for li in range(min(L, L_ref)):
            a_ = np.sort(re[:n, li], -1)
            b_ = np.sort(s["route"][li, :n].astype(np.int32), -1)
            inter = [len(np.intersect1d(x, y, assume_unique=True)) for x, y in zip(a_, b_)]
            agree.append(float(np.mean(inter)) / 8)
        # lp[p] = (log p(tok[p] | tok[:p]), tok[p], text)
        assert all(lp[p][1] == s["tok"][p] for p in ans), "logprob alignment"
        nll = -np.array([lp[p][0] for p in ans], dtype=np.float64)
        top1 = float(np.mean([top[p][0][1] == s["tok"][p] for p in ans]))
        r = {"task": s["task"], "id": s["id"], "tokens": T, "routed_rows": int(re.shape[0]),
             "layers": L, "agree_per_layer": agree, "agree_mean": float(np.mean(agree)),
             "answer_nll": float(nll.mean()), "answer_ppl": float(np.exp(nll.mean())),
             "answer_top1": top1, "prefill_s": dt}
        results.append(r)
        print(f"{r['task']:9s} {r['id']:30s} T={T:5d} route agree {r['agree_mean']:.3f} "
              f"(min layer {min(agree):.3f}) NLL {r['answer_nll']:.3f} ppl {r['answer_ppl']:6.2f} "
              f"top1 {top1:.3f}  {dt:.1f}s", flush=True)

    # long greedy decode: concatenate prompts past the QSA indexer budget (2048)
    long_ids, i = [], 0
    pool = [s for s in samples]
    while len(long_ids) < 3000 and pool:
        long_ids += pool[i % len(pool)]["tok"]
        i += 1
    t1 = time.time()
    o = eng.generate(input_ids=long_ids, sampling_params={"max_new_tokens": a.decode_tokens,
                                                           "temperature": 0.0})
    dt = time.time() - t1
    m = o["meta_info"]
    print(f"long decode: prompt {len(long_ids)} tok, {m['completion_tokens']} new in {dt:.1f}s\n"
          f"  text: {o['text'][:300]!r}", flush=True)

    # short decode speed (batch 1)
    t1 = time.time()
    o2 = eng.generate(input_ids=samples[0]["tok"][: int(np.nonzero(samples[0]['role'] == 2)[0][0])],
                      sampling_params={"max_new_tokens": 128, "temperature": 0.0})
    dt2 = time.time() - t1
    print(f"short decode: {o2['meta_info']['completion_tokens']} tok in {dt2:.2f}s "
          f"({o2['meta_info']['completion_tokens'] / dt2:.1f} tok/s incl. prefill)\n"
          f"  text: {o2['text'][:300]!r}", flush=True)

    a.out.write_text(json.dumps({
        "model": a.model, "engine_kwargs": {k: v for k, v in kw.items()}, "load_s": t_load,
        "samples": results,
        "long_decode": {"prompt_tokens": len(long_ids), "seconds": dt, "text": o["text"]},
        "short_decode": {"tokens": o2["meta_info"]["completion_tokens"], "seconds": dt2,
                         "text": o2["text"]},
    }, indent=1, ensure_ascii=False))
    eng.shutdown()


if __name__ == "__main__":
    main()
