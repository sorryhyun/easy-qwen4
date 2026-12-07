"""Unit test, no server: embed_tokens in pinned host memory and the int8 lm_head.

1. embed_tokens (sglang-src models/qwen4_exp.py ``_build_embed_tokens``): on by default, a pinned
   host table that never touches the device; the real table loads through the layer's loader and
   gathers rows equal to F.embedding on the bf16 weight, eager and in a CUDA graph.
   SGLANG_QWEN4_EMBED_OFFLOAD=0 keeps the plain device embedding.
2. lm_head int8 (layers/quantization/int8ck.py, ``int8ck_lm_head``): ParallelLMHead resolves to
   CkInt8LinearMethod only with the key (not for an mtp prefix); the stored int8 + scale from
   scripts/make_lm_head_int8.py load through the layer's loader; the logits processor takes the
   quant path; logits against the bf16 head (rel err, top-1) and a CUDA graph replay at M=1.

  .venv/bin/python tests/test_embed_lm_head.py [--dense DIR] [--lm-head DIR]
"""

import argparse
import json
import os
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn.functional as F
from safetensors import safe_open

DENSE = "data/Qwen4-35B-A3B-dense"
LM_HEAD = "data/Qwen4-35B-A3B-lm-head-int8"
MODEL = "data/qwen4-variants/nvfp4-ple-dense-int8"
INDEX = "model.safetensors.index.json"
EMBED = "model.language_model.embed_tokens.weight"


def tensor(folder, name):
    f = json.loads((Path(folder) / INDEX).read_text())["weight_map"][name]
    with safe_open(Path(folder) / f, "pt") as sf:
        return sf.get_tensor(name)


def init_parallel():
    from sglang.srt.distributed import init_distributed_environment, initialize_model_parallel
    from sglang.srt.distributed.parallel_state import monkey_patch_vllm_parallel_state
    from sglang.test.test_utils import publish_build_topology

    init_distributed_environment(backend="nccl", world_size=1, rank=0, local_rank=0,
                                 distributed_init_method="tcp://127.0.0.1:29656")
    publish_build_topology(tp_size=1)
    initialize_model_parallel()
    monkey_patch_vllm_parallel_state()


def graph_replay(fn, x):
    st = torch.cuda.Stream()
    st.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(st):
        for _ in range(3):
            fn(x)
    torch.cuda.current_stream().wait_stream(st)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        y = fn(x)
    return g, y


def check_embed(dense):
    from sglang.srt.layers.vocab_parallel_embedding import VocabParallelEmbedding
    from sglang.srt.models.qwen4_exp import Qwen4ExpModel, Qwen4ExpPinnedHostEmbedding

    w = tensor(dense, EMBED)
    vocab, hidden = w.shape
    fake = SimpleNamespace(pp_group=SimpleNamespace(is_first_rank=True))
    cfg = SimpleNamespace(vocab_size=vocab, hidden_size=hidden)
    # The model loader builds the model under its dtype as the default.
    torch.set_default_dtype(torch.bfloat16)
    free0 = torch.cuda.mem_get_info()[0]
    with torch.device("cuda"):
        emb = Qwen4ExpModel._build_embed_tokens(fake, cfg)
    used = free0 - torch.cuda.mem_get_info()[0]
    assert isinstance(emb, Qwen4ExpPinnedHostEmbedding), type(emb)
    assert emb.weight.device.type == "cpu" and emb.weight.is_pinned(), emb.weight.device
    assert emb.weight.dtype == torch.bfloat16 and tuple(emb.weight.shape) == (vocab, hidden)
    assert used < 64 << 20, f"device memory grew {used / 2**20:.0f} MiB building the offloaded table"
    emb.weight.weight_loader(emb.weight, w)
    assert torch.equal(emb.weight[:vocab], w), "table rows misplaced"

    w_gpu = w.cuda()
    for n in (1, 4, 2048):
        ids = torch.randint(0, vocab, (n,), device="cuda")
        ids[0] = vocab - 1
        assert torch.equal(emb(ids), F.embedding(ids, w_gpu)), f"gather differs at {n} ids"
    ids = torch.randint(0, vocab, (3,), device="cuda")
    g, y = graph_replay(emb, ids)
    ids.copy_(torch.randint(0, vocab, (3,), device="cuda"))
    g.replay()
    torch.cuda.synchronize()
    assert torch.equal(y, F.embedding(ids, w_gpu)), "graph replay differs"
    del w_gpu

    os.environ["SGLANG_QWEN4_EMBED_OFFLOAD"] = "0"
    try:
        with torch.device("cuda"):
            plain = Qwen4ExpModel._build_embed_tokens(fake, cfg)
    finally:
        del os.environ["SGLANG_QWEN4_EMBED_OFFLOAD"]
    assert type(plain) is VocabParallelEmbedding and plain.weight.is_cuda, type(plain)
    del plain
    torch.set_default_dtype(torch.float32)
    print(f"embed ok: pinned host table {vocab}x{hidden} bf16, device +{used / 2**20:.0f} MiB, "
          "gathers equal eager and in a graph; =0 keeps it on the GPU")


def check_lm_head(dense, lm_head_dir, model_dir):
    from sglang.srt.layers.logits_processor import should_apply_lm_head_quant_method
    from sglang.srt.layers.quantization.int8ck import CkInt8LinearMethod, Int8CkNvFp4Config
    from sglang.srt.layers.vocab_parallel_embedding import ParallelLMHead

    hf_quant = json.loads((Path(model_dir) / "config.json").read_text())["quantization_config"]
    plain_cfg = Int8CkNvFp4Config.from_config({**hf_quant, "int8ck_serialized": True})
    cfg = Int8CkNvFp4Config.from_config({**hf_quant, "int8ck_serialized": True, "int8ck_lm_head": True})
    assert cfg.int8_lm_head and not plain_cfg.int8_lm_head
    for c in (plain_cfg, cfg):  # the model sets it before building layers
        c.packed_modules_mapping = {}
    w = tensor(dense, "lm_head.weight")
    vocab, hidden = w.shape
    with torch.device("meta"):
        assert not isinstance(ParallelLMHead(vocab, hidden, quant_config=plain_cfg, prefix="lm_head")
                              .quant_method, CkInt8LinearMethod)
        assert not isinstance(ParallelLMHead(vocab, hidden, quant_config=cfg, prefix="mtp.lm_head")
                              .quant_method, CkInt8LinearMethod)
    with torch.device("cuda"):
        head = ParallelLMHead(vocab, hidden, quant_config=cfg, prefix="lm_head")
    assert isinstance(head.quant_method, CkInt8LinearMethod), type(head.quant_method)
    q, s = tensor(lm_head_dir, "lm_head.weight"), tensor(lm_head_dir, "lm_head.weight_scale")
    head.weight.weight_loader(head.weight, q)
    head.weight_scale.weight_loader(head.weight_scale, s)
    head.quant_method.process_weights_after_loading(head)
    assert head.weight.dtype == torch.int8 and torch.equal(head.weight[:vocab].cpu(), q)
    assert torch.equal(head.weight_scale[:vocab].cpu(), s)
    try:
        head.weight.weight_loader(head.weight, w)
    except ValueError:
        pass
    else:
        raise AssertionError("bf16 into the int8 lm_head did not raise")
    assert should_apply_lm_head_quant_method(head, head.quant_method), "logits path skips the method"

    def logits(x):
        return head.quant_method.apply(head, x)

    w_gpu = w.cuda()
    rows = []
    for name, x in (
        ("gaussian", torch.randn(64, hidden, device="cuda", dtype=torch.bfloat16)),
        # A head row plus noise: a peaked distribution like a real next-token step.
        ("peaked", (F.normalize(w_gpu[torch.randint(0, vocab, (64,), device="cuda")].float(), dim=-1)
                    * 40 + torch.randn(64, hidden, device="cuda") * 0.5).bfloat16()),
    ):
        y, ref = logits(x)[:, :vocab].float(), (x @ w_gpu.T).float()
        rel = ((y - ref).norm() / ref.norm()).item()
        top1 = (y.argmax(-1) == ref.argmax(-1)).float().mean().item()
        kl = F.kl_div(y.log_softmax(-1), ref.log_softmax(-1), log_target=True, reduction="batchmean").item()
        rows.append(f"{name}: rel err {rel:.4f}, top-1 {top1:.3f}, KL {kl:.2e}")
        assert rel < 0.03, (name, rel)
    x = torch.randn(1, hidden, device="cuda", dtype=torch.bfloat16)
    g, y = graph_replay(logits, x)
    x.copy_(torch.randn_like(x))
    g.replay()
    torch.cuda.synchronize()
    assert torch.equal(y, logits(x)), "graph replay differs"
    print("lm_head ok: int8 only with int8ck_lm_head (not mtp), stored rows load exactly, bf16 "
          "rejected, logits path applies it, graph replay at M=1;\n  " + "\n  ".join(rows))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dense", default=DENSE)
    ap.add_argument("--lm-head", default=LM_HEAD)
    ap.add_argument("--model", default=MODEL)
    a = ap.parse_args()
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    torch.manual_seed(0)
    init_parallel()
    check_embed(a.dense)
    check_lm_head(a.dense, a.lm_head, a.model)
    print("ok")


if __name__ == "__main__":
    main()
