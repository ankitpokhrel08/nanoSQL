"""Summarise and plot every M2 architecture experiment (runs from scripts/ablate.py).

    python scripts/plot_ablations.py      # -> artifacts/experiments/arch/{summary.json, *.png}

Per arm (mean over seeds, with the per-seed values kept for the spread):
    best_val        lowest val loss                    floor_step   first eval with val <= 0.62
    tok_s           median training tokens/sec         peak_mb      peak GPU memory
    valid           % valid SQL (500 samples)          len_0/len_1  val loss on positions 0-127 / 128-255
"""

import json
import statistics as st
from pathlib import Path

import numpy as np

from nanosql.paths import ARTIFACTS, RUNS_DIR
from nanosql.viz import AQUA, BLUE, INK2, ORANGE, SIZES, YELLOW, label_end, legend, save, setup, style

ARCH = RUNS_DIR / "arch"
OUT = ARTIFACTS / "experiments" / "arch"
FLOOR = 0.62


def load_run(run: Path) -> dict:
    recs = [json.loads(l) for l in (run / "log.jsonl").read_text().splitlines()]
    ev = [r for r in recs if "val_loss" in r]
    train = [r for r in recs if "tok_per_s" in r and r["step"] > 0]
    out = {
        "steps": [r["step"] for r in ev], "val": [r["val_loss"] for r in ev],
        "best_val": min(r["val_loss"] for r in ev),
        "floor_step": next((r["step"] for r in ev if r["val_loss"] <= FLOOR), None),
        "tok_s": st.median(r["tok_per_s"] for r in train) if train else None,
        "peak_mb": max((r.get("peak_mem_mb", 0) for r in recs), default=None),
        "grads": {r["step"]: r["layer_grad_norms"] for r in recs if "layer_grad_norms" in r},
        "train_steps": [r["step"] for r in recs if "loss" in r and "lr" in r],
        "train_loss": [r["loss"] for r in recs if "loss" in r and "lr" in r],
    }
    if (run / "eval" / "metrics.json").exists():
        out["valid"] = json.loads((run / "eval" / "metrics.json").read_text())["valid_rate"]
    if (run / "eval" / "length.json").exists():
        L = json.loads((run / "eval" / "length.json").read_text())
        out.update(len_0=L["loss_0_127"], len_1=L["loss_128_255"], per_pos=L["per_position"])
    icl = run / "eval" / "icl"
    if icl.exists():
        pts = []
        for f in sorted(icl.glob("step_*.newline.json")):
            s = json.loads(f.read_text())["summary"]
            pts.append((int(f.name.split(".")[0].split("_")[1]), s["1"]["pick_rate"]))
        out["icl"] = pts
    return out


def load_all() -> dict:
    arms = {}
    for arm in sorted(ARCH.glob("*/*")):
        seeds = [load_run(s) for s in sorted(arm.glob("s*")) if (s / "done").exists()]
        if seeds:
            arms[f"{arm.parent.name}/{arm.name}"] = seeds
    return arms


def agg(seeds, key):
    vals = [s[key] for s in seeds if s.get(key) is not None]
    return {"mean": float(np.mean(vals)), "min": float(min(vals)), "max": float(max(vals)), "n": len(vals),
            "values": vals} if vals else None


def mean_curve(seeds, xkey="steps", ykey="val"):
    n = min(len(s[ykey]) for s in seeds)
    return seeds[0][xkey][:n], np.mean([s[ykey][:n] for s in seeds], axis=0)


def plot_flags(arms):
    """E1 / E2 / E4a / E5-kv2 vs the baseline: val loss curves (mean over seeds), zoomed on the approach to the floor."""
    fig, axes = setup(1, 1, figsize=(9, 5.2))
    ax = axes[0][0]
    style(ax, "Val loss vs step: one flag at a time vs the GPT-2-style baseline (mean over seeds)")
    series = [("baseline/gpt2", "baseline (GPT-2 style)", INK2), ("E1/rmsnorm", "RMSNorm", BLUE),
              ("E2/swiglu", "SwiGLU", ORANGE), ("E4a/rope", "RoPE", AQUA), ("E5/llama_kv2", "nanoLLaMA (all)", YELLOW)]
    for key, name, color in series:
        if key in arms:
            x, y = mean_curve(arms[key])
            ax.plot(x, y, color=color, linewidth=2, label=name)
    ax.axhline(FLOOR, color=INK2, linewidth=0.8, linestyle=":")
    ax.text(1990, FLOOR + 0.002, "0.62 = 'reached the floor'", ha="right", fontsize=8.5, color=INK2)
    ax.set_ylim(0.6, 0.72)
    ax.set_xlim(200, 2000)
    ax.set_xlabel("step", color=INK2, fontsize=9)
    ax.set_ylabel("val loss", color=INK2, fontsize=9)
    legend(ax, loc="upper right")
    save(fig, OUT / "flags.png")


def plot_icl(arms):
    fig, axes = setup(1, 1, figsize=(9, 5))
    ax = axes[0][0]
    style(ax, "E4c: in-context copying (K = 1) vs training step, bursty data")
    for key, name, color in [("E4c/gpt2_bursty", "GPT-2 style (learned positions)", INK2),
                             ("E4c/rope_bursty", "RoPE", AQUA), ("E4c/llama_bursty", "nanoLLaMA", YELLOW)]:
        if key not in arms:
            continue
        for i, s in enumerate(arms[key]):
            x, y = zip(*s["icl"])
            ax.plot(x, [100 * v for v in y], color=color, linewidth=2, marker="o", markersize=4,
                    linestyle="-" if i == 0 else (0, (4, 2)), label=name if i == 0 else None)
    ax.set_ylim(0, 105)
    ax.set_xlabel("step (solid / dashed = two seeds)", color=INK2, fontsize=9)
    ax.set_ylabel("% completions that copy the context city", color=INK2, fontsize=9)
    legend(ax, loc="lower right")
    save(fig, OUT / "icl_vs_step.png")


def plot_length(arms):
    fig, axes = setup(1, 1, figsize=(9, 5))
    ax = axes[0][0]
    style(ax, "E4b: loss per position, trained on 128 tokens, evaluated on 256")
    for key, name, color in [("E4b/gpt2_b128", "learned positions (stops at 128)", INK2),
                             ("E4b/rope_b128", "RoPE", AQUA), ("E4b/llama_b128", "nanoLLaMA", YELLOW),
                             ("baseline/gpt2", "reference: trained on 256", BLUE)]:
        if key not in arms:
            continue
        pp = np.mean([s["per_pos"] for s in arms[key]], axis=0)
        k = 8  # smooth: per-position loss is noisy
        sm = np.convolve(pp, np.ones(k) / k, mode="valid")
        ax.plot(np.arange(len(sm)) + k // 2, sm, color=color, linewidth=2, label=name)
    ax.axvline(128, color=INK2, linewidth=0.8, linestyle=":")
    ax.text(130, ax.get_ylim()[1] * 0.98 if False else 0.9, "trained length", fontsize=8.5, color=INK2)
    ax.set_ylim(0.4, 1.2)
    ax.set_xlabel("position in the sequence", color=INK2, fontsize=9)
    ax.set_ylabel("val loss at that position", color=INK2, fontsize=9)
    legend(ax, loc="upper right")
    save(fig, OUT / "length.png")


def plot_gqa(arms, bench):
    fig, axes = setup(1, 2, figsize=(13, 4.8))
    a, b = axes[0]
    kv = [6, 3, 2, 1]
    style(a, "E5: K/V heads vs loss, training speed, cache size")
    losses = [agg(arms[f"E5/llama_kv{g}"], "best_val") for g in kv]
    a.errorbar(range(4), [l["mean"] for l in losses], yerr=[[l["mean"] - l["min"] for l in losses],
               [l["max"] - l["mean"] for l in losses]], color=BLUE, marker="o", linewidth=2, capsize=4)
    for i, l in enumerate(losses):
        a.annotate(f"{l['mean']:.4f}", (i, l["mean"]), xytext=(8, 4), textcoords="offset points", fontsize=8.5, color=INK2)
    a.set_xticks(range(4), [f"{g} K/V heads" for g in kv])
    a.set_ylim(0.6, 0.62)
    a.set_ylabel("best val loss (bars = seed range)", color=INK2, fontsize=9)
    if bench:
        rows = {r["arch"]: r for r in bench["rows"] if r["batch"] == 16 and r["length"] == max(x["length"] for x in bench["rows"])}
        mb = [rows[f"llama_kv{g}"]["cache_mb"] for g in kv]
        txt = "   ".join(f"{g}: {m:.0f} MB" for g, m in zip(kv, mb))
        a.text(0.0, 0.02, f"KV cache, batch 16 x 256 tokens (fp32):  {txt}", transform=a.transAxes, fontsize=8.5, color=INK2)

    style(b, "GQA uptraining: MHA checkpoint pooled to 2 K/V heads")
    up = arms.get("E5/llama_kv6to2_uptrain")
    if up:
        s = up[0]
        b.plot(s["steps"], s["val"], color=ORANGE, linewidth=2, marker="o", markersize=4, label="pooled 6 -> 2, then trained")
        scratch = agg(arms["E5/llama_kv2"], "best_val")["mean"]
        b.axhline(scratch, color=BLUE, linewidth=1.2, linestyle=(0, (4, 3)), label=f"2 K/V heads from scratch, 2000 steps ({scratch:.3f})")
        b.set_yscale("log")
        b.set_yticks([0.6, 0.7, 0.8, 1.0, 1.4], ["0.6", "0.7", "0.8", "1.0", "1.4"])
        b.minorticks_off()
        b.set_xlabel("uptraining step (100 = 5% of the original 2000)", color=INK2, fontsize=9)
        b.set_ylabel("val loss", color=INK2, fontsize=9)
        legend(b, loc="upper right")
    save(fig, OUT / "gqa.png")


def plot_bench(bench):
    fig, axes = setup(1, 1, figsize=(9, 5))
    ax = axes[0][0]
    style(ax, f"E3: generation speed with and without the KV cache ({bench['device']})")
    rows = [r for r in bench["rows"] if r["arch"] in ("gpt2", "llama_kv2")]
    for arch, color in (("gpt2", BLUE), ("llama_kv2", ORANGE)):  # colour = architecture, line style = batch
        for B, dash in ((1, (0, (4, 3))), (16, "-")):
            rs = sorted((r for r in rows if r["arch"] == arch and r["batch"] == B), key=lambda r: r["length"])
            if not rs:
                continue
            x = [r["length"] for r in rs]
            ax.plot(x, [r["speedup"] for r in rs], color=color, linewidth=2, linestyle=dash, marker="o",
                    label=f"{'GPT-2 style' if arch == 'gpt2' else 'nanoLLaMA'}, batch {B}")
            if B == 16:
                label_end(ax, x[-1], rs[-1]["speedup"], f"x{rs[-1]['speedup']:.1f}", color)
    ax.axhline(1, color=INK2, linewidth=0.8, linestyle=":")
    ax.set_xlabel("tokens generated", color=INK2, fontsize=9)
    ax.set_ylabel("speedup = time without cache / time with cache", color=INK2, fontsize=9)
    legend(ax, loc="upper left")
    save(fig, OUT / "kv_cache.png")


def plot_prenorm(arms):
    fig, axes = setup(1, 2, figsize=(13, 4.8))
    a, b = axes[0]
    style(a, "E6: early val loss at 24 layers")
    keys = [k for k in arms if k.startswith(("E6/", "E6b/")) and "L24" in k]
    colors = {"post": ORANGE, "pre": BLUE}
    for k in sorted(keys):
        s = arms[k][0]
        name = k.split("/")[1]
        dash = ":" if "noclip" in name else ("-" if "wu0" in name else (0, (4, 2)))  # solid / dashed warmup / dotted no clip
        alpha = 0.45 if "plaininit" in name else 1.0
        a.plot(s["steps"], s["val"], color=colors[name.split("_")[0]], linestyle=dash, linewidth=2, alpha=alpha, label=name)
    a.set_yscale("log")
    a.set_xlim(0, 800)
    a.set_ylim(0.6, 8)
    a.set_yticks([0.6, 1, 2, 4, 8], ["0.6", "1", "2", "4", "8"])
    a.minorticks_off()
    a.set_xlabel("step", color=INK2, fontsize=9)
    a.set_ylabel("val loss", color=INK2, fontsize=9)
    legend(a, loc="upper right", fontsize=7.5)

    style(b, "Gradient norm per block at init (24 layers)")
    for k in sorted(keys):
        name = k.split("/")[1]
        g = arms[k][0]["grads"].get(0)
        if g and "wu0" in name:
            b.plot(range(1, len(g) + 1), g, color=colors[name.split("_")[0]], linewidth=2,
                   alpha=0.45 if "plaininit" in name else 1.0, linestyle="-" if "noclip" not in name else (0, (4, 2)),
                   label=name.replace("_wu0_L24", ""))
    b.set_yscale("log")
    b.set_yticks([0.1, 0.3, 1, 3, 10], ["0.1", "0.3", "1", "3", "10"])
    b.minorticks_off()
    b.set_xlabel("block (1 = next to the embeddings, 24 = next to the output)", color=INK2, fontsize=9)
    b.set_ylabel("gradient norm (before clipping)", color=INK2, fontsize=9)
    legend(b, loc="upper right")
    save(fig, OUT / "prenorm.png")


def main():
    arms = load_all()
    bench_f = OUT / "E3" / "bench.json"
    bench = json.loads(bench_f.read_text()) if bench_f.exists() else None
    summary = {k: {m: agg(v, m) for m in ("best_val", "floor_step", "tok_s", "peak_mb", "valid", "len_0", "len_1")}
               for k, v in arms.items()}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))
    fmt = lambda a, f: "-" if a is None else f.format(a["mean"]) + (f" [{f.format(a['min'])}-{f.format(a['max'])}]" if a["n"] > 1 else "")
    print(f"{'arm':32s} {'n':>2s}  {'best val':22s} {'floor step':18s} {'tok/s':>8s} {'valid':>7s} {'len 0-127':>9s} {'128-255':>8s}")
    for k, v in summary.items():
        n = v["best_val"]["n"]
        tok = f"{v['tok_s']['mean']:,.0f}" if v["tok_s"] else "-"
        val = f"{100 * v['valid']['mean']:.1f}%" if v["valid"] else "-"
        l0 = f"{v['len_0']['mean']:.4f}" if v["len_0"] else "-"
        l1 = f"{v['len_1']['mean']:.4f}" if v["len_1"] else "N/A"
        print(f"{k:32s} {n:2d}  {fmt(v['best_val'], '{:.4f}'):22s} {fmt(v['floor_step'], '{:.0f}'):18s} {tok:>8s} {val:>7s} {l0:>9s} {l1:>8s}")
    plot_flags(arms)
    if any(k.startswith("E4c/") for k in arms):
        plot_icl(arms)
    if any(k.startswith("E4b/") for k in arms):
        plot_length(arms)
    if "E5/llama_kv2" in arms:
        plot_gqa(arms, bench)
    if bench:
        plot_bench(bench)
    if any(k.startswith("E6") for k in arms):
        plot_prenorm(arms)


if __name__ == "__main__":
    main()
