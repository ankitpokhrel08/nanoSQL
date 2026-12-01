"""Mini GPT-3 Fig 3.1: val loss vs training compute, one curve per model size.

    python scripts/plot_scaling.py          # reads artifacts/runs/scaling/sql_*/ -> artifacts/experiments/scaling/

Compute C = 6 * N * D FLOPs (N = params, D = tokens seen): each token costs ~2N FLOPs forward and ~4N backward.
Left: every eval point vs compute, plus the frontier (lowest loss reached at each compute budget).
Right: best val loss vs N, fitted with L(N) = L_inf + A * N^-alpha. L_inf is the irreducible loss: the floor that
no model size can beat on this data (the randomness the generator puts into literal values).
"""

import json

import numpy as np

from nanosql.paths import ARTIFACTS, RUNS_DIR
from nanosql.viz import INK2, SIZES, label_end, legend, save, setup, style

OUT = ARTIFACTS / "experiments" / "scaling"


def load_runs():
    runs = []
    for d in sorted(RUNS_DIR.glob("scaling/sql_*"), key=lambda p: json.loads((p / "config.json").read_text())["n_params"]):
        cfg = json.loads((d / "config.json").read_text())
        tokens_per_step = cfg["train"]["batch_size"] * cfg["train"]["grad_accum"] * cfg["model"]["block_size"]
        evals = [json.loads(l) for l in (d / "log.jsonl").read_text().splitlines()]
        evals = [r for r in evals if "val_loss" in r and r["step"] > 0]
        n = cfg["n_params"]
        runs.append({"name": d.name, "n_params": n,
                     "compute": [6 * n * r["step"] * tokens_per_step for r in evals],
                     "val_loss": [r["val_loss"] for r in evals], "train_loss": [r["train_loss"] for r in evals]})
    return runs


def frontier(runs):
    """Lower envelope over all runs: the lowest val loss reached so far at each compute budget."""
    pts = sorted((c, l) for r in runs for c, l in zip(r["compute"], r["val_loss"]))
    out, best = [], float("inf")
    for c, l in pts:
        if l < best:
            out.append((c, l))
            best = l
    return out


def fit_size_law(n, loss):
    """L(N) = L_inf + A * N^-alpha (Kaplan et al. 2020, eq. 1.1 plus a floor). Grid over L_inf, linear fit in
    log space for A and alpha; returns the L_inf with the smallest error."""
    n, loss = np.array(n, float), np.array(loss, float)
    best = None
    for l_inf in np.linspace(0.5, loss.min() - 1e-4, 2000):
        slope, log_a = np.polyfit(np.log(n), np.log(loss - l_inf), 1)
        err = float(((l_inf + np.exp(log_a) * n ** slope - loss) ** 2).mean())
        if best is None or err < best[0]:
            best = (err, float(l_inf), float(np.exp(log_a)), float(-slope))
    err, l_inf, a, alpha = best
    return {"L_inf": l_inf, "A": a, "alpha": alpha, "rmse": err ** 0.5}


def main():
    runs = load_runs()
    final = [min(r["val_loss"]) for r in runs]
    law = fit_size_law([r["n_params"] for r in runs], final)
    fig, axes = setup(1, 2, figsize=(13, 5.2))
    a, b = axes[0]
    colors = SIZES[-len(runs):]

    style(a, "Val loss vs training compute")
    for r, color in zip(runs, colors):
        a.plot(r["compute"], r["val_loss"], color=color, linewidth=2, label=f"{r['n_params'] / 1e6:.1f}M params")
    f = frontier(runs)
    a.plot(*zip(*f), color=INK2, linewidth=1.2, linestyle=(0, (4, 3)), label="best loss at each compute")
    a.axhline(law["L_inf"], color=INK2, linewidth=0.8, linestyle=":")
    a.text(min(r["compute"][0] for r in runs), law["L_inf"] - 0.006,
           f"fitted floor {law['L_inf']:.3f}", fontsize=8.5, color=INK2, va="top")
    a.set_xscale("log")
    a.set_ylim(0.59, 0.80)
    a.set_xlabel("compute C = 6 · N · tokens (FLOPs, log scale)", color=INK2, fontsize=9)
    a.set_ylabel("val loss (nats/token)", color=INK2, fontsize=9)
    legend(a, loc="upper right")

    style(b, "Best val loss vs model size (same 33M tokens)")
    ns = [r["n_params"] for r in runs]
    xs = np.geomspace(min(ns) * 0.7, max(ns) * 1.5, 100)
    b.plot(xs, law["L_inf"] + law["A"] * xs ** -law["alpha"], color=INK2, linewidth=1.2, linestyle=(0, (4, 3)),
           label=f"fit  L = {law['L_inf']:.3f} + A·N^-{law['alpha']:.2f}")
    b.axhline(law["L_inf"], color=INK2, linewidth=0.8, linestyle=":")
    for r, l, color in zip(runs, final, colors):
        label_end(b, r["n_params"], l, f"{l:.3f}", color, dy=8)
    b.set_xscale("log")
    b.set_xticks(ns, [f"{n / 1e6:.1f}M" for n in ns])
    b.minorticks_off()
    b.set_ylim(0.59, 0.66)
    b.set_xlim(min(ns) * 0.6, max(ns) * 2)
    b.set_xlabel("parameters N (log scale)", color=INK2, fontsize=9)
    legend(b, loc="upper right")
    save(fig, OUT / "scaling.png")

    summary = {"size_law": law, "frontier_end": f[-1],
               "runs": [{"name": r["name"], "n_params": r["n_params"], "final_val": r["val_loss"][-1],
                         "best_val": min(r["val_loss"]), "final_train": r["train_loss"][-1],
                         "excess_over_floor": min(r["val_loss"]) - law["L_inf"], "compute": r["compute"][-1]}
                        for r in runs]}
    (OUT / "scaling.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
