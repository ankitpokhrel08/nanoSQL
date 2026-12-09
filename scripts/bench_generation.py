"""E3: how much does the KV cache speed up generation, and how much memory does it take?

    python scripts/bench_generation.py          # -> artifacts/experiments/arch/E3/bench.json

Speed doesn't depend on the weights, so models are freshly initialised at M1 size. For each architecture,
generation length and batch size: greedy-generate with and without the cache, time it (best of 3), and check
both paths produce identical tokens.
"""

import argparse
import json
import time

import torch

from nanosql.model.config import gpt2, llama
from nanosql.model.gpt import GPT
from nanosql.paths import ARTIFACTS
from nanosql.training.pretrain import pick_device

OUT = ARTIFACTS / "experiments" / "arch" / "E3"
ARCHS = {"gpt2": gpt2(dropout=0.0), **{f"llama_kv{g}": llama(dropout=0.0, n_kv_head=g) for g in (6, 3, 2, 1)}}


def timed(device, fn, repeats):
    best = float("inf")
    for _ in range(repeats):
        if device == "cuda":
            torch.cuda.synchronize()
        t = time.perf_counter()
        out = fn()
        if device == "cuda":
            torch.cuda.synchronize()
        best = min(best, time.perf_counter() - t)
    return best, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lengths", type=int, nargs="+", default=[64, 128, 255])  # 1 prompt token + 255 = block_size
    ap.add_argument("--batches", type=int, nargs="+", default=[1, 16])
    ap.add_argument("--repeats", type=int, default=3)
    args = ap.parse_args()
    device = pick_device("auto")

    rows = []
    for arch, cfg in ARCHS.items():
        torch.manual_seed(0)
        model = GPT(cfg).to(device).eval()
        for B in args.batches:
            prompt = torch.zeros(B, 1, dtype=torch.long, device=device)
            for L in args.lengths:
                gen = lambda c: model.generate(prompt, L, temperature=0, use_cache=c)
                t_on, out_on = timed(device, lambda: gen(True), args.repeats)
                t_off, out_off = timed(device, lambda: gen(False), args.repeats)
                r = {"arch": arch, "batch": B, "length": L, "tok_s_cache": B * L / t_on, "tok_s_nocache": B * L / t_off,
                     "speedup": t_off / t_on, "identical": bool(torch.equal(out_on, out_off)),
                     "cache_mb": model.new_cache(B).nbytes() / 2**20, "n_params": model.num_params()}
                rows.append(r)
                print(f"{arch:10s} B={B:2d} L={L:3d}  cache {r['tok_s_cache']:8,.0f} tok/s  no cache "
                      f"{r['tok_s_nocache']:8,.0f} tok/s  x{r['speedup']:.1f}  identical={r['identical']}  "
                      f"cache {r['cache_mb']:.1f} MB")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "bench.json").write_text(json.dumps({"device": device, "rows": rows}, indent=2))


if __name__ == "__main__":
    main()
