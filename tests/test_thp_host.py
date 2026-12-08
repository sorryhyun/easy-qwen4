"""Huge-page pinned host memory and the expert-cache read-ahead (sglang-src qwen4-local:
srt/utils/thp_host.py, layers/moe/paged_experts/prefetch.py). Seconds, no server.

  pinned_empty: exact size, on huge pages, a GPU kernel reads it through its host address (UVA,
                as the PLE gather and the paged-expert gather do), freed with its last view
  read-ahead:   trusted fill_store over real cache files restores every layer from one thread's
                reads, skips entries of another key and staging files, frees what is not taken
  timing:       19 GB-scale rate of pinned_empty vs cudaHostAlloc on 2 GiB
"""

import ctypes
import os
import tempfile
import time

import torch
import triton
import triton.language as tl

from sglang.srt.layers.moe.paged_experts import expert_cache as ec
from sglang.srt.utils import thp_host


@triton.jit
def _read_host(src, dst, n, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    p = src.to(tl.int64).to(tl.pointer_type(tl.int32))
    tl.store(dst + offs, tl.load(p + offs, mask=offs < n), mask=offs < n)


def anon_huge_kb():
    for line in open("/proc/self/smaps_rollup"):
        if line.startswith("AnonHugePages:"):
            return int(line.split()[1])


def test_pinned_empty():
    n = 64 << 20  # int32 elements: 256 MiB
    before = anon_huge_kb()
    t = thp_host.pinned_empty((n,), torch.int32)
    assert t.shape == (n,) and t.dtype == torch.int32 and t.data_ptr() % 4096 == 0
    huge = (anon_huge_kb() - before) << 10
    assert huge >= 0.9 * n * 4, f"only {huge >> 20} MiB on huge pages"
    t.copy_(torch.arange(n, dtype=torch.int32))
    out = torch.empty(n, dtype=torch.int32, device="cuda")
    _read_host[(triton.cdiv(n, 4096),)](t.data_ptr(), out, n, BLOCK=4096)
    assert torch.equal(out.cpu(), t), "GPU read through the host address differs"
    view = t[5:].view(torch.uint8)  # a view keeps the mapping
    ptr = t.data_ptr()
    del t
    assert int(view[0]) == 5
    del view
    # Freed (unregistered + unmapped): registering a new mapping works, and the old range is
    # no longer registered.
    rc = int(torch.cuda.cudart().cudaHostUnregister(ptr))
    assert rc != 0, "the range was still registered after its last view went"
    thp_host.pinned_empty((n,), torch.int32)
    print(f"pinned_empty: {n * 4 >> 20} MiB on huge pages, GPU reads it, freed with its views")


class Loads:
    def __init__(self, e, k):
        self.num_experts, self.num_slots, self.keep = e, k, set()

    def read_ahead(self, experts):
        pass

    def page_out(self, experts):
        pass


class Step:
    def __init__(self, rows, e, k):
        self.loads, self.rows_like, self.runs = Loads(e, k), rows, 0

    def run(self, experts, out=None):
        self.runs += 1
        return {}


def host_of(rows, e, seed):
    g = torch.Generator().manual_seed(seed)
    return {
        "w13": torch.randint(-(2**31), 2**31 - 1, (e, *rows["w13"][0]), generator=g, dtype=torch.int32),
        "s": torch.randn((e,), generator=g).to(torch.bfloat16),
    }


def test_read_ahead():
    os.environ["SGLANG_PAGED_EXPERTS_TRUST_CACHE"] = "1"
    E, K = 16, 4
    rows = {"w13": ((64, 1024), torch.int32), "s": ((), torch.bfloat16)}
    key, of = "k" * 64, "0123456789ab" + "f" * 52
    with tempfile.TemporaryDirectory() as d:
        def cache(i, of=of):
            name = f"model.layers.{i}.mlp.experts"
            header = {"version": ec._VERSION, "key": key, "layer": name, "of": of}
            return ec.ExpertCache(os.path.join(d, f"{name}-{of[:12]}.experts"), header)

        written = {}
        for i in (0, 1, 2, 10):  # 10 sorts after 2: natural order
            written[i] = host_of(rows, E, i)
            cache(i).write(written[i])
        cache(3, of="9" * 64).write(host_of(rows, E, 3))  # another key: not read ahead
        open(os.path.join(d, ".staging-1-2-x-model.layers.4.mlp.experts-0123456789ab.experts"), "wb").close()
        assert not ec._write_failed

        for i in (0, 1, 2):
            step = Step(rows, E, K)
            store = ec.fill_store(step, cache(i), width=K)
            assert step.runs == 1
            for name in rows:
                assert torch.equal(store.host[name], written[i][name]), (i, name)
            gpu = store.host["w13"].to("cuda", non_blocking=True)  # a pinned copy
            torch.cuda.synchronize()
            assert torch.equal(gpu.cpu(), written[i]["w13"])
        ahead = ec._prefetch[0]
        assert ahead.taken == 3 and set(map(os.path.basename, ahead._futures)) == {
            f"model.layers.10.mlp.experts-{of[:12]}.experts"
        }, list(ahead._futures)
        ec.loading_done()  # layer 10 was read ahead, never taken: freed here
        assert not ec._prefetch
    print("read-ahead: 3 layers restored from the read-ahead, other key and staging skipped")


def test_rate():
    nbytes = 2 << 30
    t0 = time.perf_counter()
    t = thp_host.pinned_empty((nbytes,), torch.uint8)
    thp = time.perf_counter() - t0
    del t
    from sglang.srt.distributed.device_communicators.cuda_wrapper import CudaRTLibrary

    lib = CudaRTLibrary()
    t0 = time.perf_counter()
    p = lib.cudaHostAlloc(nbytes).value
    cha = time.perf_counter() - t0
    lib.cudaFreeHost(ctypes.c_void_p(p))
    print(f"2 GiB pinned: huge pages {nbytes / thp / 1e9:.1f} GB/s, cudaHostAlloc {nbytes / cha / 1e9:.1f} GB/s")
    assert thp < cha


def main():
    torch.cuda.init()
    torch.zeros(1, device="cuda")
    test_pinned_empty()
    test_read_ahead()
    test_rate()
    print("OK")


if __name__ == "__main__":
    main()
