"""Unit test for sglang-src paged_experts/stats.py, without a server (seconds, small GPU memory).

Checks that the decode counter runs inside CUDA graph capture and counts correctly on replay,
and that maybe_write skips during capture and writes outside it.

  SGLANG_PAGED_EXPERTS_STATS=/tmp/x.json .venv/bin/python tests/test_paged_stats.py
"""

import json
import os
import sys
import tempfile

path = os.environ.setdefault("SGLANG_PAGED_EXPERTS_STATS", os.path.join(tempfile.mkdtemp(), "stats.json"))

import torch  # noqa: E402

from sglang.srt.layers.moe.paged_experts import stats  # noqa: E402


def main():
    dev = torch.device("cuda")
    E = 256
    counter = stats.new_device_counter(dev)
    assert counter is not None
    topk = torch.tensor([[3, 7, 7, -1]], dtype=torch.int32, device=dev)  # 2 distinct, 1 padding
    count = torch.tensor([1], dtype=torch.int32, device=dev)  # 1 miss per step

    # eager
    stats.count_device_step(counter, topk, E, count)
    torch.cuda.synchronize()
    assert counter.tolist() == [1, 2, 1], counter.tolist()

    # capture on a side stream (as SGLang does), then replay 3 times
    g = torch.cuda.CUDAGraph()
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        stats.count_device_step(counter, topk, E, count)  # warmup outside capture
    torch.cuda.current_stream().wait_stream(s)
    with torch.cuda.graph(g):
        stats.count_device_step(counter, topk, E, count)
        stats.maybe_write()  # must be a no-op while capturing
    for _ in range(3):
        g.replay()
    torch.cuda.synchronize()
    assert counter.tolist() == [5, 10, 5], counter.tolist()  # 1 eager + 1 warmup + 3 replays
    assert not os.path.exists(path), "maybe_write wrote during capture"

    # outside capture it writes (precopy.counts() is {} without an installed model)
    stats.maybe_write()
    snap = json.load(open(path))
    assert snap["device"] == {"layer_steps": 5, "distinct": 10, "misses": 5}, snap
    print("ok", snap)


if __name__ == "__main__":
    sys.exit(main())
