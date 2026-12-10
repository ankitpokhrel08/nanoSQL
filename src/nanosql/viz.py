"""Shared matplotlib style for every plot in scripts/ (one look across the README).

Colours (validated for colour-vision deficiency on SURFACE with the dataviz palette checker):
    BLUE, ORANGE, AQUA, YELLOW  categorical slots 1-4: different things (models, splits)
    SIZES                ordinal blue ramp, light -> dark: ordered things (model sizes)
"""

import matplotlib.pyplot as plt

SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
BLUE, ORANGE, AQUA, YELLOW = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
SIZES = ["#86b6ef", "#3987e5", "#1c5cab", "#0d366b"]


def setup(nrows=1, ncols=1, figsize=(13, 8.5)):
    plt.rcParams["font.family"] = ["Helvetica Neue", "Helvetica", "Arial", "sans-serif"]
    return plt.subplots(nrows, ncols, figsize=figsize, facecolor=SURFACE, squeeze=False)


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


def label_end(ax, x, y, text, color, dy=0):
    ax.annotate(text, (x, y), xytext=(6, dy), textcoords="offset points", va="center", fontsize=9, color=INK2)
    ax.plot([x], [y], "o", color=color, markersize=5, markeredgecolor=SURFACE, markeredgewidth=1.5)


def bars(ax, groups, series, colors, names):
    w = 0.8 / len(series)
    for j, (vals, c, name) in enumerate(zip(series, colors, names)):
        xs = [i + (j - (len(series) - 1) / 2) * (w + 0.02) for i in range(len(groups))]
        ax.bar(xs, vals, w, color=c, label=name, edgecolor=SURFACE, linewidth=2)
        for x, v in zip(xs, vals):
            ax.text(x, v + 1, f"{v:.0f}", ha="center", va="bottom", fontsize=8, color=INK2)
    ax.set_xticks(range(len(groups)), groups)


def legend(ax, **kw):
    ax.legend(**{"frameon": False, "fontsize": 9, "labelcolor": INK2, **kw})


def save(fig, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(pad=2)
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    print(f"wrote {path}")
