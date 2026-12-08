"""fill_store with SGLANG_PAGED_EXPERTS_TRUST_CACHE (sglang-src paged_experts/expert_cache.py).

Mock step / loads / cache, a small pinned store on the GPU host side; seconds, no server.
  trust=1, cache hit:  one step.run (the paged layout), no byte compare, the cached bytes kept
  trust=0, cache hit:  the checked groups run again and are compared (a stale cache rebuilds)
  trust=1, cache miss: the build path as before (every expert, then saved)
"""

import os

import torch

from sglang.srt.layers.moe.paged_experts import expert_cache as ec

E, K, ROW = 32, 8, (4,)


class Loads:
    def __init__(self):
        self.num_experts, self.num_slots, self.keep = E, K, set()
        self.read_ahead_calls, self.paged_out = [], []

    def read_ahead(self, experts):
        self.read_ahead_calls.append(list(experts))

    def page_out(self, experts):
        self.paged_out.append(list(experts))


class Step:
    """Expert e's rows are all e (+ offset: a stale cache)."""

    def __init__(self, offset=0):
        self.loads, self.offset, self.runs = Loads(), offset, []
        self.rows_like = {"w": (ROW, torch.float32)}

    def run(self, experts, out=None):
        self.runs.append(list(experts))
        rows = {
            "w": torch.tensor(experts, dtype=torch.float32)[:, None].expand(-1, *ROW)
            + self.offset
        }
        if out is not None:
            out["w"].copy_(rows["w"])
            return out
        return rows

    def mixing_experts(self):
        return []

    def check_mixing(self, store):
        pass


class Cache:
    def __init__(self, hit):
        self.hit, self.path, self.saved, self.stale = hit, "/tmp/x/layer", False, None

    def read(self, host):
        if self.hit:
            host["w"].copy_(torch.arange(E, dtype=torch.float32)[:, None].expand(-1, *ROW))
        return self.hit

    def warn_stale(self, group):
        self.stale = group

    def save(self, host):
        self.saved = True


def fill(trust, hit, offset=0):
    os.environ["SGLANG_PAGED_EXPERTS_TRUST_CACHE"] = "1" if trust else "0"
    step, cache = Step(offset), Cache(hit)
    store = ec.fill_store(step, cache, width=K)
    return step, cache, store


def main():
    torch.cuda.init()
    expected = torch.arange(E, dtype=torch.float32)[:, None].expand(-1, *ROW)

    step, cache, store = fill(trust=True, hit=True, offset=100)  # stale, but trusted
    assert len(step.runs) == 1, step.runs
    assert step.loads.read_ahead_calls == [list(range(K))], step.loads.read_ahead_calls
    assert step.loads.paged_out == [list(range(K))]
    assert not cache.saved and cache.stale is None
    assert torch.equal(store.host["w"], expected)
    print("trust=1 hit: 1 run, cached bytes kept, no compare")

    step, cache, store = fill(trust=False, hit=True)
    assert len(step.runs) == 4, step.runs  # 0..t-1, last t, sampled t, 1..t
    assert not cache.saved and cache.stale is None
    print(f"trust=0 hit: {len(step.runs)} runs, compared, restored")

    step, cache, store = fill(trust=False, hit=True, offset=100)
    assert cache.stale == list(range(K)) and cache.saved
    assert torch.equal(store.host["w"], expected + 100)
    print("trust=0 stale: rebuilt and saved")

    step, cache, store = fill(trust=True, hit=False)
    assert cache.saved and torch.equal(store.host["w"], expected)
    print(f"trust=1 miss: built ({len(step.runs)} runs) and saved")
    print("OK")


if __name__ == "__main__":
    main()
