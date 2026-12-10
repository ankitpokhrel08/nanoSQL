"""Plot M3 results: execution accuracy on the 4 test splits, per arm (mean over seeds, dots = seeds).

    python scripts/plot_nl2sql.py      # -> artifacts/experiments/nl2sql/{results.png, summary.json}
"""

import json
from collections import defaultdict

import numpy as np

from nanosql.paths import ARTIFACTS, RUNS_DIR
from nanosql.viz import AQUA, BLUE, INK2, ORANGE, SURFACE, YELLOW, legend, save, setup, style

OUT = ARTIFACTS / "experiments" / "nl2sql"
SPLITS = [("val", "val (random)"), ("test_phrasing", "unseen wording"), ("test_template", "unseen query shape"),
          ("test_human", "your 176 questions")]
ARMS = [("E1/scratch", "scratch"), ("E1/finetune", "SQL pretrain + fine-tune"),
        ("E2/scratch_nomask", "scratch, no masking"), ("E2/finetune_nomask", "fine-tune, no masking"),
        ("E3/scratch_big", "scratch, 25M"), ("E3/finetune_big", "fine-tune, 25M")]
COLORS = [BLUE, ORANGE, AQUA, YELLOW]


def main():
    res = defaultdict(lambda: defaultdict(list))
    levels = defaultdict(lambda: defaultdict(list))
    for f in RUNS_DIR.glob("nl2sql/E*/*/s*/eval/nl2sql.json"):
        arm = "/".join(f.parts[-5:-3])
        for split, m in json.loads(f.read_text()).items():
            res[arm][split].append(100 * m["exec_acc"])
            for lvl, v in m["by_level"].items():
                levels[(arm, split)][lvl].append(100 * v["exec_acc"])
    arms = [(a, n) for a, n in ARMS if a in res]
    fig, axes = setup(1, 1, figsize=(13, 5.4))
    ax = axes[0][0]
    style(ax, "Question -> SQL: execution accuracy by test split (bars = mean over seeds, dots = each seed)")
    w = 0.8 / len(SPLITS)
    for j, ((split, label), c) in enumerate(zip(SPLITS, COLORS)):
        xs = np.arange(len(arms)) + (j - (len(SPLITS) - 1) / 2) * w
        means = [np.mean(res[a][split]) if res[a][split] else 0 for a, _ in arms]
        ax.bar(xs, means, w * 0.92, color=c, label=label, edgecolor=SURFACE, linewidth=1.5)
        for x, (a, _), mval in zip(xs, arms, means):
            ax.scatter([x] * len(res[a][split]), res[a][split], s=9, color=INK2, zorder=3)
            ax.text(x, mval + 1.5, f"{mval:.0f}", ha="center", fontsize=7.5, color=INK2)
    ax.set_xticks(range(len(arms)), [n for _, n in arms], fontsize=9)
    ax.set_ylim(0, 108)
    ax.set_ylabel("% of questions whose SQL returns the gold rows", color=INK2, fontsize=9)
    legend(ax, loc="upper right", ncol=4)
    save(fig, OUT / "results.png")
    summary = {a: {s: {"mean": float(np.mean(v)), "seeds": v} for s, v in res[a].items()} for a, _ in arms}
    summary["by_level"] = {f"{a}|{s}": {l: float(np.mean(v)) for l, v in lv.items()} for (a, s), lv in levels.items()}
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))
    for a, n in arms:
        print(f"{n:26s}", "  ".join(f"{s[:13]:13s} {np.mean(res[a][s]):5.1f}" for s, _ in SPLITS if res[a][s]))


if __name__ == "__main__":
    main()
