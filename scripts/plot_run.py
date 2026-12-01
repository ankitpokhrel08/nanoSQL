"""Plot a training run: loss curves, SQL validity over training, level mix, held-out completion.

    python scripts/plot_run.py artifacts/runs/pretrain/gpt2_sql      # -> <run>/plots/training.png
"""

import argparse
import json
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt

from nanosql.evaluation.sql_validity import classify_level
from nanosql.paths import CORPUS_DIR

SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
BLUE, ORANGE = "#2a78d6", "#eb6834"  # categorical slots 1-2 (validated: CVD-safe on this surface)


def style(ax, title):
    ax.set_facecolor(SURFACE)
    ax.set_title(title, loc="left", fontsize=11, color=INK, fontweight="bold", pad=10)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=9, length=0)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def label_end(ax, x, y, text, color):
    ax.annotate(text, (x, y), xytext=(6, 0), textcoords="offset points", va="center", fontsize=9, color=INK2)
    ax.plot([x], [y], "o", color=color, markersize=5, markeredgecolor=SURFACE, markeredgewidth=1.5)


def bars(ax, groups, series, colors, names):
    w = 0.38
    for j, (vals, c, name) in enumerate(zip(series, colors, names)):
        xs = [i + (j - (len(series) - 1) / 2) * (w + 0.02) for i in range(len(groups))]
        ax.bar(xs, vals, w, color=c, label=name, edgecolor=SURFACE, linewidth=2)
        for x, v in zip(xs, vals):
            ax.text(x, v + 1, f"{v:.0f}", ha="center", va="bottom", fontsize=8, color=INK2)
    ax.set_xticks(range(len(groups)), groups)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run", type=Path)
    args = ap.parse_args()
    run = args.run
    recs = [json.loads(l) for l in (run / "log.jsonl").read_text().splitlines()]
    evals = [r for r in recs if "val_loss" in r]
    batch = [r for r in recs if "loss" in r and "lr" in r]
    sql = [r for r in recs if "valid_sql" in r]

    plt.rcParams["font.family"] = "Helvetica Neue, Helvetica, Arial, sans-serif".split(", ")
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5), facecolor=SURFACE)
    (a, b), (c, d) = axes

    # A: loss
    style(a, "Loss (log scale)")
    a.plot([r["step"] for r in batch], [r["loss"] for r in batch], color=BLUE, linewidth=1, alpha=0.35)
    a.plot([r["step"] for r in evals], [r["train_loss"] for r in evals], color=BLUE, linewidth=2, label="train")
    a.plot([r["step"] for r in evals], [r["val_loss"] for r in evals], color=ORANGE, linewidth=2, label="val (unseen query shapes)")
    a.set_yscale("log")
    a.set_yticks([0.6, 1, 2, 4, 8], ["0.6", "1", "2", "4", "8"])
    a.minorticks_off()
    a.set_xlabel("step", color=INK2, fontsize=9)
    a.annotate(f"start ≈ ln(2048) = {evals[0]['val_loss']:.2f}", (0, evals[0]["val_loss"]), xytext=(200, 6.5),
               fontsize=9, color=INK2)
    a.legend(frameon=False, fontsize=9, labelcolor=INK2, loc="upper center")

    # inset: the plateau, linear scale, eval points only
    ins = a.inset_axes([0.40, 0.30, 0.56, 0.38])
    ins.set_facecolor(SURFACE)
    late = [r for r in evals if r["step"] >= 500]
    ins.plot([r["step"] for r in late], [r["train_loss"] for r in late], color=BLUE, linewidth=2)
    ins.plot([r["step"] for r in late], [r["val_loss"] for r in late], color=ORANGE, linewidth=2)
    for s_ in ins.spines.values():
        s_.set_color(GRID)
    ins.tick_params(colors=INK2, labelsize=8, length=0)
    ins.grid(axis="y", color=GRID, linewidth=0.8)
    ins.set_title("zoom: step ≥ 500 (plateau)", fontsize=8.5, color=INK2, loc="left")
    last = evals[-1]
    label_end(ins, last["step"], last["val_loss"], f"val {last['val_loss']:.3f}", ORANGE)
    ins.annotate(f"train {last['train_loss']:.3f}", (last["step"], last["train_loss"]), xytext=(6, -8),
                 textcoords="offset points", fontsize=8.5, color=INK2)
    ins.set_xlim(400, last["step"] * 1.18)

    # B: validity over training
    style(b, "Generated SQL quality during training (100 samples / point)")
    xs = [r["step"] for r in sql]
    b.plot(xs, [100 * r["valid_sql"] for r in sql], color=BLUE, linewidth=2, marker="o", markersize=5,
           markeredgecolor=SURFACE, label="valid (executes on shop.db)")
    b.plot(xs, [100 * r["novel_valid"] for r in sql], color=ORANGE, linewidth=2, marker="o", markersize=5,
           markeredgecolor=SURFACE, label="valid and not in train set")
    b.axhline(90, color=INK2, linewidth=1, linestyle=(0, (4, 3)))
    b.text(xs[-1], 91.5, "target 90%", ha="right", fontsize=9, color=INK2)
    b.set_ylim(-3, 105)
    b.set_ylabel("% of samples", color=INK2, fontsize=9)
    b.set_xlabel("step", color=INK2, fontsize=9)
    b.legend(frameon=False, fontsize=9, labelcolor=INK2, loc="lower right")

    # C: level mix, corpus vs generated
    style(c, "Difficulty mix: training corpus vs model samples")
    train = (CORPUS_DIR / "train.txt").read_text().splitlines()
    corpus = Counter(classify_level(q) for q in train)
    gen = json.loads((run / "eval" / "metrics.json").read_text())["levels"]
    groups = ["L1 single table", "L2 aggregate", "L3 join", "L4 multi-join / subquery"]
    bars(c, groups, [[100 * corpus[i] / len(train) for i in (1, 2, 3, 4)], [100 * gen[str(i)] for i in (1, 2, 3, 4)]],
         [BLUE, ORANGE], ["training corpus", "500 model samples (valid)"])
    c.set_ylabel("% of queries", color=INK2, fontsize=9)
    c.set_ylim(0, 50)
    c.legend(frameon=False, fontsize=9, labelcolor=INK2)

    # D: held-out completion
    style(d, "Held-out test: finish the first half of unseen val queries")
    h = json.loads((run / "eval" / "heldout.json").read_text())
    pl = h["per_level"]
    bars(d, [f"L{i}\n(n={pl[str(i)]['n']})" for i in (1, 2, 3, 4)],
         [[100 * pl[str(i)]["valid_rate"] for i in (1, 2, 3, 4)], [100 * pl[str(i)]["exact_rate"] for i in (1, 2, 3, 4)]],
         [BLUE, ORANGE], ["completion executes", "completion == original query"])
    d.set_ylim(0, 115)
    d.set_ylabel("% of val queries", color=INK2, fontsize=9)
    d.legend(frameon=False, fontsize=9, labelcolor=INK2, loc="upper left", ncol=2)

    fig.tight_layout(pad=2)
    out = run / "plots"
    out.mkdir(exist_ok=True)
    fig.savefig(out / "training.png", dpi=150, facecolor=SURFACE)
    print(f"wrote {out / 'training.png'}")


if __name__ == "__main__":
    main()
