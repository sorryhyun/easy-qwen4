"""Decode speed of a running Qwen4 server (serve.sh): tok/s excluding prefill, per context length and batch.

For each case it streams N greedy tokens (ignore_eos) and times from the first streamed token to
the last, so prefill/TTFT is reported separately. Batch > 1 sends that many concurrent requests
with distinct prompts; tok/s is the aggregate.

  .venv/bin/python bench_decode.py [--ctx 200,1000,3600] [--bs 1,2,4] [--n 256] [--out runs/bench.json]
      [--text 'sglang-src/docs/**/*.md*']

The default prompts come from the reference samples (13.9K tokens). --text tokenizes the matching
files instead (the server's model folder tokenizer; sglang-src's docs give 2.3M tokens), for
contexts past that, with each batch's prompts spread over the pool so they do not overlap.
"""

import argparse
import glob
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import requests

REF = Path("data/Qwen4-35B-A3B/analysis/out")
STATS = Path(__file__).resolve().parent / "runs/paged-stats.json"  # serve.sh's SGLANG_PAGED_EXPERTS_STATS


def read_stats(url):
    """Cumulative paged-experts counters. The server writes them from eager (prefill) steps only,
    at most every 0.2 s, so a probe flushes the decode counts; it needs > K/top_k tokens to take the eager path."""
    if not STATS.exists():
        return None
    t0 = STATS.stat().st_mtime
    deadline = time.time() + 5
    while STATS.stat().st_mtime == t0 and time.time() < deadline:
        time.sleep(0.25)
        requests.post(f"{url}/generate", timeout=60, json={
            "input_ids": list(range(1000, 1064)), "sampling_params": {"max_new_tokens": 1, "temperature": 0.0}})
    return json.loads(STATS.read_text())


def stats_delta(a, b):
    if a is None or b is None:
        return {}
    out = {}
    for path in ("device", "eager"):
        d = {k: b[path][k] - a[path][k] for k in b[path]}
        if d["distinct"]:
            d["hit"] = 1 - d["misses"] / d["distinct"]
        out[path] = d
    out["precopy"] = {k: b["precopy"].get(k, 0) - a["precopy"].get(k, 0) for k in b.get("precopy", {})}
    return out


def token_pool():
    ids = []
    for task in ("translate", "tag2nl"):
        d = np.load(REF / f"{task}.npz")
        for i in range(len(d["ids"])):
            ids += d[f"tok_{i}"].tolist()
    return ids


def stream_one(url, ids, n):
    t0 = time.perf_counter()
    first = last = None
    count = 0
    with requests.post(f"{url}/generate", stream=True, timeout=3600, json={
            "input_ids": ids, "stream": True,
            "sampling_params": {"max_new_tokens": n, "temperature": 0.0, "ignore_eos": True}}) as r:
        r.raise_for_status()
        for line in r.iter_lines():
            if not line.startswith(b"data:") or line == b"data: [DONE]":
                continue
            m = json.loads(line[5:])["meta_info"]
            now = time.perf_counter()
            if first is None:
                first = now
            last, count = now, m["completion_tokens"]
    return {"ttft": first - t0, "decode_s": last - first, "tokens": count}


def text_pool(pattern, model_path):
    from transformers import AutoTokenizer

    files = sorted(glob.glob(pattern, recursive=True))
    tok = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    return tok.encode("\n\n".join(open(f, errors="ignore").read() for f in files))


def run_case(url, pool, ctx, bs, n, spread=False):
    if ctx >= len(pool):
        raise SystemExit(f"ctx {ctx} needs a pool longer than {len(pool)} tokens (--text)")
    if spread:
        prompts = [pool[i * (len(pool) - ctx) // bs:][:ctx] for i in range(bs)]
    else:
        prompts = [pool[i * 997 % (len(pool) - ctx):][:ctx] for i in range(bs)]
    s0 = read_stats(url)
    with ThreadPoolExecutor(bs) as ex:
        rs = list(ex.map(lambda p: stream_one(url, p, n), prompts))
    st = stats_delta(s0, read_stats(url))
    dec_tokens = sum(r["tokens"] - 1 for r in rs)
    span = max(r["ttft"] + r["decode_s"] for r in rs) - min(r["ttft"] for r in rs)
    return {"ctx": ctx, "bs": bs, "n": n, "ttft_s": float(np.mean([r["ttft"] for r in rs])),
            "per_req_tok_s": float(np.mean([(r["tokens"] - 1) / r["decode_s"] for r in rs])),
            "aggregate_tok_s": dec_tokens / span, "paged": st}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:30000")
    ap.add_argument("--ctx", default="200,1000,3600")
    ap.add_argument("--bs", default="1,2,4")
    ap.add_argument("--n", type=int, default=256)
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--out", type=Path, default=Path("runs/bench.json"))
    ap.add_argument("--text", help="glob of text files to tokenize as the prompt pool")
    a = ap.parse_args()

    info = requests.get(f"{a.url}/get_server_info", timeout=30).json()
    print(f"server: {info.get('model_path')}, kv {info.get('kv_cache_dtype')}, "
          f"paged {info.get('enable_paged_experts')}, mem {info.get('mem_fraction_static')}", flush=True)
    pool = text_pool(a.text, info["model_path"]) if a.text else token_pool()
    if a.text:
        print(f"pool: {len(pool)} tokens from {a.text}", flush=True)
    for _ in range(a.warmup):
        run_case(a.url, pool, 200, 1, 32)

    rows = []
    print(f"{'ctx':>5} {'bs':>3} {'ttft s':>7} {'tok/s/req':>10} {'tok/s total':>12} "
          f"{'dec hit':>8} {'miss/lyr/step':>13} {'distinct':>8} {'pre used/plan':>14}")
    for ctx in map(int, a.ctx.split(",")):
        for bs in map(int, a.bs.split(",")):
            r = run_case(a.url, pool, ctx, bs, a.n, spread=bool(a.text))
            rows.append(r)
            dv, pc = r["paged"].get("device", {}), r["paged"].get("precopy", {})
            ls = max(dv.get("layer_steps", 0), 1)
            print(f"{ctx:5d} {bs:3d} {r['ttft_s']:7.2f} {r['per_req_tok_s']:10.1f} {r['aggregate_tok_s']:12.1f} "
                  f"{dv.get('hit', float('nan')):8.3f} {dv.get('misses', 0) / ls:13.2f} "
                  f"{dv.get('distinct', 0) / ls:8.2f} {pc.get('used', 0):>6}/{pc.get('planned', 0):<7}", flush=True)
    a.out.write_text(json.dumps({"server": {k: info.get(k) for k in (
        "model_path", "kv_cache_dtype", "mem_fraction_static", "enable_paged_experts",
        "paged_experts_num_resident", "context_length")}, "text": a.text, "rows": rows}, indent=1))


if __name__ == "__main__":
    main()
