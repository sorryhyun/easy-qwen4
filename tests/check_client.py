"""Teacher-forced forward check of a running Qwen4 SGLang server (serve.sh) against analysis/route.py.

Same metrics as check_forward.py, but over HTTP, so a bug here never costs a model reload:
  - routing agreement per layer: mean |server top-8 ∩ reference top-8| / 8 over all tokens
  - answer-token NLL / ppl / top-1 from input logprobs, asked in CHUNK-token windows
  - long greedy decode past the QSA indexer budget, and a 128-token batch-1 decode
Each sample is appended to OUT.jsonl as it finishes; a failing sample is logged and skipped.
Samples already in OUT.jsonl are skipped (delete it to rerun).

  .venv/bin/python tests/check_client.py OUT.jsonl [--tasks translate,tag2nl] [--limit N] [--skip-decode]
"""

import argparse
import base64
import json
import time
import traceback
from pathlib import Path

import numpy as np
import requests

REF = Path("data/Qwen4-35B-A3B/analysis/out")
CHUNK = 256


def load_ref(task):
    d = np.load(REF / f"{task}.npz")
    return [{"task": task, "id": str(sid), "tok": d[f"tok_{i}"].tolist(),
             "role": d[f"role_{i}"], "route": d[f"route_{i}"]} for i, sid in enumerate(d["ids"])]


class Server:
    def __init__(self, url):
        self.url = url.rstrip("/")

    def generate(self, ids, max_new=1, ignore_eos=False, **kw):
        r = requests.post(f"{self.url}/generate", json={
            "input_ids": ids, "sampling_params": {"max_new_tokens": max_new, "temperature": 0.0,
                                                  "ignore_eos": ignore_eos}, **kw},
            timeout=3600)
        r.raise_for_status()
        return r.json()

    def info(self):
        r = requests.get(f"{self.url}/get_server_info", timeout=30)
        r.raise_for_status()
        return r.json()


def routed_experts(meta, n_layers):
    re = meta["routed_experts"]
    re = np.frombuffer(base64.b64decode(re), dtype=np.int32) if isinstance(re, str) else np.asarray(re, np.int32)
    return re.reshape(-1, n_layers, 8)


def answer_logprobs(srv, tok, ans):
    """{pos: (logprob of tok[pos], top-1 id)} for every answer position.

    Entry 0 of input_*_logprobs is always None (its logit sits one position earlier),
    so a window for positions [p0, p1) starts at p0 - 1."""
    lp = {}
    for p0 in range(int(ans[0]), int(ans[-1]) + 1, CHUNK):
        p1 = min(p0 + CHUNK, len(tok))
        start = p0 - 1
        m = srv.generate(tok[:p1], return_logprob=True, logprob_start_len=start, top_logprobs_num=1)["meta_info"]
        toks, tops = m["input_token_logprobs"], m["input_top_logprobs"]
        assert len(toks) == p1 - start, (len(toks), p1 - start)
        for i in range(1, len(toks)):
            p = start + i
            assert toks[i][1] == tok[p], ("logprob alignment", p, toks[i][1], tok[p])
            lp[p] = (toks[i][0], tops[i][0][1])
    return lp


def check_sample(srv, s, n_layers):
    tok, T = s["tok"], len(s["tok"])
    ans = np.nonzero(s["role"] == 2)[0]
    t1 = time.time()
    m = srv.generate(tok, return_routed_experts=True)["meta_info"]
    dt = time.time() - t1
    re = routed_experts(m, n_layers)
    n = min(T, re.shape[0])
    agree = []
    for li in range(min(n_layers, s["route"].shape[0])):
        a_ = np.sort(re[:n, li], -1)
        b_ = np.sort(s["route"][li, :n].astype(np.int32), -1)
        agree.append(float(np.mean([len(np.intersect1d(x, y, assume_unique=True)) for x, y in zip(a_, b_)])) / 8)
    lp = answer_logprobs(srv, tok, ans)
    nll = -np.array([lp[p][0] for p in ans], dtype=np.float64)
    top1 = float(np.mean([lp[p][1] == tok[p] for p in ans]))
    return {"task": s["task"], "id": s["id"], "tokens": T, "answer_tokens": len(ans), "routed_rows": int(re.shape[0]),
            "agree_per_layer": agree, "agree_mean": float(np.mean(agree)), "answer_nll": float(nll.mean()),
            "answer_ppl": float(np.exp(nll.mean())), "answer_top1": top1, "prefill_s": dt}


def decode_checks(srv, samples):
    long_ids, i = [], 0
    while len(long_ids) < 3000:
        long_ids += samples[i % len(samples)]["tok"]
        i += 1
    t1 = time.time()
    # the concatenated prompt ends on an answer's end token, so EOS must be ignored to decode past it
    o = srv.generate(long_ids, max_new=256, ignore_eos=True)
    dt = time.time() - t1
    print(f"long decode: prompt {len(long_ids)} tok, {o['meta_info']['completion_tokens']} new in {dt:.1f}s\n"
          f"  text: {o['text'][:300]!r}", flush=True)
    s0 = samples[0]
    prompt = s0["tok"][: int(np.nonzero(s0["role"] == 2)[0][0])]
    t1 = time.time()
    o2 = srv.generate(prompt, max_new=128)
    dt2 = time.time() - t1
    ntok = o2["meta_info"]["completion_tokens"]
    print(f"short decode: {ntok} tok in {dt2:.2f}s ({ntok / dt2:.1f} tok/s incl. prefill)\n"
          f"  text: {o2['text'][:300]!r}", flush=True)
    return {"long": {"prompt_tokens": len(long_ids), "seconds": dt, "text": o["text"]},
            "short": {"tokens": ntok, "seconds": dt2, "tok_s": ntok / dt2, "text": o2["text"]}}


def summarize(rows):
    for task in sorted({r["task"] for r in rows}):
        rs = [r for r in rows if r["task"] == task]
        ppl, top1 = [r["answer_ppl"] for r in rs], [r["answer_top1"] for r in rs]
        print(f"{task:9s} n={len(rs):2d}  ppl {min(ppl):.2f}-{max(ppl):.2f} (mean NLL "
              f"{np.mean([r['answer_nll'] for r in rs]):.3f})  top1 {min(top1):.2f}-{max(top1):.2f}  "
              f"route agree {np.mean([r['agree_mean'] for r in rs]):.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--url", default="http://127.0.0.1:30000")
    ap.add_argument("--tasks", default="translate,tag2nl")
    ap.add_argument("--limit", type=int, default=0, help="samples per task (0 = all)")
    ap.add_argument("--skip-decode", action="store_true")
    ap.add_argument("--decode-only", action="store_true")
    a = ap.parse_args()

    srv = Server(a.url)
    info = srv.info()
    model = info.get("model_path")
    n_layers = json.loads((Path(model) / "config.json").read_text())["text_config"]["num_hidden_layers"]
    print(f"server: {model}, {n_layers} layers, kv {info.get('kv_cache_dtype')}, "
          f"mem {info.get('mem_fraction_static')}", flush=True)

    samples = []
    for task in a.tasks.split(","):
        rs = load_ref(task)
        samples += rs[: a.limit] if a.limit else rs

    rows = [json.loads(l) for l in a.out.read_text().splitlines()] if a.out.exists() else []
    done = {(r["task"], r["id"]) for r in rows if r.get("kind") == "sample"}
    if not done:
        with a.out.open("a") as f:
            f.write(json.dumps({"kind": "server", "info": {k: info.get(k) for k in (
                "model_path", "kv_cache_dtype", "mem_fraction_static", "enable_paged_experts",
                "paged_experts_num_resident", "moe_runner_backend", "context_length")}}) + "\n")
    for s in [] if a.decode_only else samples:
        if (s["task"], s["id"]) in done:
            continue
        try:
            r = check_sample(srv, s, n_layers)
        except Exception:
            print(f"FAILED {s['task']} {s['id']}:\n{traceback.format_exc()}", flush=True)
            continue
        rows.append({"kind": "sample", **r})
        with a.out.open("a") as f:
            f.write(json.dumps(rows[-1]) + "\n")
        print(f"{r['task']:9s} {r['id']:30s} T={r['tokens']:5d} route agree {r['agree_mean']:.3f} "
              f"(min layer {min(r['agree_per_layer']):.3f}) NLL {r['answer_nll']:.3f} ppl {r['answer_ppl']:6.2f} "
              f"top1 {r['answer_top1']:.3f}  {r['prefill_s']:.1f}s", flush=True)

    summarize([r for r in rows if r.get("kind") == "sample"])
    if not a.skip_decode:
        try:
            d = decode_checks(srv, samples)
            with a.out.open("a") as f:
                f.write(json.dumps({"kind": "decode", **d}, ensure_ascii=False) + "\n")
        except Exception:
            print(f"FAILED decode:\n{traceback.format_exc()}", flush=True)


if __name__ == "__main__":
    main()
