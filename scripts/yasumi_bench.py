"""Comic-explanation bench against the running server: yasumi/q*.png, answer key yasumi/answer.md.

Sends each image with one prompt at the given reasoning efforts (chat_template_kwargs), the model
card's thinking-mode sampling (temperature 1.0, top_p 0.95, top_k 20), and writes
{"q1-high": {content, reasoning, finish, usage, sec}, ...} like runs/yasumi-1207.json. The server
splits the reasoning out (--reasoning-parser qwen4); without a parser the content, decoded with
special tokens kept, is split at </think>.
Prints each answer under its key from answer.md (`Q1: ...` lines); grading is by reading them.

  .venv/bin/python scripts/yasumi_bench.py --effort high --out runs/yasumi-X.json  (make yasumi)
  .venv/bin/python scripts/yasumi_bench.py --show runs/yasumi-X.json  (print a saved run)
"""

import argparse
import base64
import json
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PROMPT = "이 만화를 해석해줘."
SPECIAL = ("<|im_end|>", "<|endoftext|>")


def split_reasoning(text):
    """(reasoning, answer) of a completion decoded with special tokens kept."""
    for tok in SPECIAL:
        text = text.replace(tok, "")
    reasoning, sep, answer = text.partition("</think>")
    if not sep:  # no thinking block closed: all of it is the answer (or a cut-off think)
        return None, text.strip()
    return reasoning.replace("<think>", "").strip(), answer.strip()


def answer_key(folder):
    key = {}
    for line in (Path(folder) / "answer.md").read_text().splitlines():
        q, sep, text = line.partition(":")
        if sep and q.strip().lower().startswith("q"):
            key[q.strip().lower()] = text.strip()
    return key


def show(results, key):
    for name, r in results.items():
        q = name.split("-")[0].lower()
        u = r["usage"]
        print(f"\n{'=' * 30} {name}  ({u['completion_tokens']} tok, {r['sec']} s, {r['finish']})")
        print(f"[정답] {key.get(q, '?')}")
        print(f"[답]\n{r['content']}")


def ask(url, image, effort, max_tokens):
    data_url = "data:image/png;base64," + base64.b64encode(image.read_bytes()).decode()
    body = {
        "model": "default",
        "messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": data_url}},
            {"type": "text", "text": PROMPT},
        ]}],
        "max_tokens": max_tokens,
        "temperature": 1.0, "top_p": 0.95, "top_k": 20,
        "chat_template_kwargs": {"reasoning_effort": effort},
        "skip_special_tokens": False,
    }
    req = urllib.request.Request(url + "/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    t = time.time()
    with urllib.request.urlopen(req, timeout=1800) as r:
        out = json.load(r)
    choice = out["choices"][0]
    msg = choice["message"]
    reasoning, answer = split_reasoning(msg["content"] or "")
    if msg.get("reasoning_content"):
        reasoning = msg["reasoning_content"].strip()
    return {
        "content": answer,
        "reasoning": reasoning,
        "finish": choice["finish_reason"],
        "usage": out["usage"],
        "sec": round(time.time() - t, 1),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=str(ROOT / "yasumi"))
    ap.add_argument("--effort", default="high", help="comma list of off,low,high,xhigh")
    ap.add_argument("--max-tokens", type=int, default=6000)
    ap.add_argument("--url", default="http://127.0.0.1:30000")
    ap.add_argument("--out")
    ap.add_argument("--show", metavar="JSON", help="print a saved run against the key, no requests")
    a = ap.parse_args()
    key = answer_key(a.dir)
    if a.show:
        show(json.loads(Path(a.show).read_text()), key)
        return
    if not a.out:
        ap.error("--out is required unless --show")
    results = {}
    for image in sorted(Path(a.dir).glob("q*.png")):
        for effort in a.effort.split(","):
            name = f"{image.stem}-{effort}"
            results[name] = r = ask(a.url, image, effort, a.max_tokens)
            u = r["usage"]
            print(f"{name}: {u['prompt_tokens']} + {u['completion_tokens']} tok, {r['sec']} s, "
                  f"{r['finish']}", flush=True)
            Path(a.out).write_text(json.dumps(results, ensure_ascii=False, indent=1))
    show(results, key)
    print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()
