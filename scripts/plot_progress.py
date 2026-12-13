"""The README's headline chart: execution accuracy at each milestone, on the two tests that span the project.

    python scripts/plot_progress.py        # -> reports/progress.png

Numbers are copied from the milestone reports (each links the run that produced it):
    Ankit's 100    100 hand-written questions on the shop database (from M3.5 on; M3 scored on the same set)
    Spider dev     1,034 questions over 20 databases never seen in training (from M5 on)
"""

from pathlib import Path

from nanosql import viz

STAGES = ["M3\nours, 11M", "M4\nours, 27M\n+ English", "M3.5\nQwen 0.5B\n+ LoRA", "M5\nQwen 0.5B\n+ Spider",
          "M5\n+ voting", "M6\nCoder 1.5B", "M6\nCoder 3B", "M7\nCoder 1.5B\n+ RL"]
HUMAN = [28, 40.5, 66, 70, 72, 90, 90, 85]
SPIDER = [None, None, 19.3, 48.5, 56.5, 64.1, 67.4, 67.9]


def main():
    fig, axs = viz.setup(figsize=(12, 5.2))
    ax = axs[0][0]
    viz.style(ax, "Execution accuracy by milestone (%)")
    xs = range(len(STAGES))
    for ys, color, name in [(HUMAN, viz.BLUE, "Ankit's 100 (shop database, seen in training)"),
                            (SPIDER, viz.ORANGE, "Spider dev (20 databases never seen)")]:
        pts = [(x, y) for x, y in zip(xs, ys) if y is not None]
        ax.plot([x for x, _ in pts], [y for _, y in pts], "-o", color=color, linewidth=2, markersize=8,
                markeredgecolor=viz.SURFACE, markeredgewidth=2, label=name)
        for x, y in pts:
            ax.annotate(f"{y:g}", (x, y), xytext=(0, 9 if color == viz.BLUE else -16), textcoords="offset points",
                        ha="center", fontsize=9, color=viz.INK2)
    ax.axvspan(-0.5, 1.5, color=viz.GRID, alpha=0.35, linewidth=0)
    ax.text(0.5, 3, "our own models,\nbuilt from scratch", ha="center", fontsize=8.5, color=viz.INK2)
    ax.text(4.5, 3, "pretrained Qwen + LoRA", ha="center", fontsize=8.5, color=viz.INK2)
    ax.set_xticks(list(xs), STAGES, fontsize=8.5)
    ax.set_ylim(0, 100)
    ax.set_xlim(-0.5, len(STAGES) - 0.5)
    viz.legend(ax, loc="upper left")
    viz.save(fig, Path("reports/progress.png"))


if __name__ == "__main__":
    main()
