"""M4 step 4: training throughput of a config on this GPU, so the token budget can be chosen before launching.

    python scripts/bench_pretrain.py configs/pretrain/m4_english.py          # ~5 min on a T4

Runs real training steps (fp16 autocast + GradScaler, AdamW, the config's micro-batch) on random tokens for each of
    manual attention | SDPA      x      eager | torch.compile
and prints tokens/s, peak memory and which SDPA kernels this GPU can run, then the hours needed for 600M / 1B tokens.
"""

import argparse
import json
import time

import torch

from nanosql.model.gpt import GPT
from nanosql.paths import RUNS_DIR
from nanosql.training.pretrain import load_config


def sdpa_kernels() -> dict:
    """Try each fused kernel alone on a small fp16 causal problem: which ones does this GPU support?"""
    from torch.nn.attention import SDPBackend, sdpa_kernel

    q = torch.randn(2, 8, 512, 64, device="cuda", dtype=torch.float16)
    out = {}
    for name, b in [("flash", SDPBackend.FLASH_ATTENTION), ("mem_efficient", SDPBackend.EFFICIENT_ATTENTION),
                    ("math", SDPBackend.MATH)]:
        try:
            with sdpa_kernel(b):
                torch.nn.functional.scaled_dot_product_attention(q, q, q, is_causal=True)
            out[name] = True
        except RuntimeError:
            out[name] = False
    return out


def bench(mcfg, tcfg, use_sdpa: bool, compile_: bool, seconds: float) -> dict:
    mcfg.use_sdpa = use_sdpa
    torch.manual_seed(0)
    model = GPT(mcfg).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, fused=True)
    scaler = torch.amp.GradScaler("cuda")
    fwd = torch.compile(model) if compile_ else model
    B, T = tcfg.batch_size, mcfg.block_size
    torch.cuda.reset_peak_memory_stats()

    def step():
        x = torch.randint(mcfg.vocab_size, (B, T), device="cuda")
        with torch.autocast("cuda", dtype=torch.float16):
            loss = fwd(x, x)[1]
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        opt.zero_grad(set_to_none=True)

    t0 = time.time()
    for _ in range(5):  # warm-up (and compilation)
        step()
    torch.cuda.synchronize()
    warm = time.time() - t0
    n, t0 = 0, time.time()
    while time.time() - t0 < seconds:
        step()
        n += 1
    torch.cuda.synchronize()
    tps = n * B * T / (time.time() - t0)
    r = {"sdpa": use_sdpa, "compile": compile_, "tok_per_s": round(tps), "peak_mem_gb": round(
        torch.cuda.max_memory_allocated() / 2**30, 2), "warmup_s": round(warm)}
    print(r, flush=True)
    del model, opt, fwd
    torch.cuda.empty_cache()
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--seconds", type=float, default=45)
    args = ap.parse_args()
    tcfg, mcfg = load_config(args.config)
    mcfg.vocab_size = 8192
    n = GPT(mcfg).num_params()
    emb = mcfg.vocab_size * mcfg.d_model
    info = {"gpu": torch.cuda.get_device_name(), "capability": torch.cuda.get_device_capability(),
            "torch": torch.__version__, "params_m": round(n / 1e6, 2), "non_embedding_params_m": round((n - emb) / 1e6, 2),
            "micro_batch": tcfg.batch_size, "block_size": mcfg.block_size, "sdpa_kernels": sdpa_kernels()}
    print(info, flush=True)
    runs = [bench(mcfg, tcfg, s, c, args.seconds) for s, c in [(False, False), (True, False), (False, True), (True, True)]]
    best = max(runs, key=lambda r: r["tok_per_s"])
    info["runs"], info["best"] = runs, best
    info["hours_one_t4"] = {f"{b / 1e6:.0f}M": round(b / best["tok_per_s"] / 3600, 2) for b in (600e6, 1e9)}
    print(json.dumps(info, indent=2))
    out = RUNS_DIR / "m4" / "bench.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
