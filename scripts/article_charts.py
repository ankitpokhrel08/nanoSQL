"""Charts for the write-up, drawn like notes in a notebook: sketchy bars on graph paper, red-pen circles and notes.

    python scripts/article_charts.py          # -> artifacts/article/{1_the_climb,2_what_each_idea_bought,3_harder_questions,
                                              #    m1_learning_sql, m15_in_context, m2_llama, m3_shapes, m4_english, m5_any_database,
#    m6_coder_voting, m7_rl}.png

Font: Kalam (Google Fonts, OFL) in artifacts/article/fonts/. Numbers come from the milestone reports; the RL row
(M7) reads artifacts/runs/anyschema/coder15_rl/eval.json and shows "running" until that file exists.
"""

import json

import matplotlib
import matplotlib.lines

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Ellipse, Rectangle

from nanosql.paths import ARTIFACTS, RUNS_DIR

OUT = ARTIFACTS / "article"
for f in (OUT / "fonts").glob("*.ttf"):
    font_manager.fontManager.addfont(str(f))

W, H, DPI = 1600, 1000, 200  # layout in 1600 x 1000 units, saved at 2x for sharp text
BG, GRID, MARGIN, INK, SOFT = "#FDFDFB", "#D9E4F3", "#F2A7B0", "#22252B", "#5A5F69"
BLUE, RED, PENCIL, HIGHLIGHT = "#2457A6", "#D7263D", "#A3ABB6", "#FFE45C"
HAND = "Kalam"


def rl_result():
    """M7 numbers if the RL run has finished, else None."""
    f = RUNS_DIR / "anyschema" / "coder15_rl" / "eval.json"
    if not f.exists():
        return None
    d = json.loads(f.read_text())
    pct = lambda x: round(100 * x, 1)  # noqa: E731
    return {"spider": pct(d["spider_dev"]["exec_acc"]), "human": pct(d["test_human"]["exec_acc"]),
            "levels": {int(k): pct(v["exec_acc"]) for k, v in d["spider_dev"]["by_level"].items()}}


# ---------------------------------------------------------------------------
# drawing kit
# ---------------------------------------------------------------------------
def pt(px):
    return px * 0.72  # 1 layout unit = 1/100 inch


def sketchy(artist, wobble=1.0):
    artist.set_sketch_params(scale=2.2 * wobble, length=90, randomness=8)
    return artist


class Page:
    def __init__(self, w=W, h=H):
        self.fig = plt.figure(figsize=(w / 100, h / 100), dpi=DPI, facecolor=BG)
        ax = self.ax = self.fig.add_axes([0, 0, 1, 1])
        ax.set_xlim(0, w)
        ax.set_ylim(h, 0)
        ax.axis("off")
        for x in range(0, w, 32):
            ax.plot([x, x], [0, h], color=GRID, lw=0.7, zorder=0)
        for y in range(0, h, 32):
            ax.plot([0, w], [y, y], color=GRID, lw=0.7, zorder=0)
        ax.plot([150, 150], [0, h], color=MARGIN, lw=1.6, zorder=0)

    def text(self, x, y, s, px, color=INK, bold=False, ha="left", va="center", rot=0, **kw):
        self.ax.text(x, y, s, fontsize=pt(px), family=kw.pop("family", HAND), color=color, weight="bold" if bold else "normal",
                     ha=ha, va=va, rotation=rot, linespacing=1.05, zorder=6, **kw)

    def bar(self, x, y, w, h, color, alpha=0.85, dashed=False):
        if w <= 0:
            return
        if not dashed:
            self.ax.add_patch(sketchy(Rectangle((x, y), w, h, facecolor=color, edgecolor="none", alpha=alpha,
                                                zorder=3), 0.6))
        self.ax.add_patch(sketchy(Rectangle((x, y), w, h, fill=False, edgecolor=INK, lw=1.6, zorder=4,
                                            linestyle=(0, (5, 4)) if dashed else "-")))

    def highlight(self, x, y, w, h=34):
        self.ax.add_patch(sketchy(Rectangle((x, y - h / 2), w, h, facecolor=HIGHLIGHT, edgecolor="none",
                                            alpha=0.75, zorder=1), 1.5))

    def circle(self, x, y, w, h, angle=-8):
        for k in range(2):  # a pen loop goes round a bit more than once
            self.ax.add_patch(sketchy(Ellipse((x + k * 3, y - k * 2), w + k * 10, h + k * 6, angle=angle + 4 * k,
                                              fill=False, edgecolor=RED, lw=2.2, zorder=7), 1.2))

    def note(self, x, y, s, to=None, frm=None, px=22, rad=0.25):
        """Red-pen note, left edge at x, centred on y; optional arrow from `frm` (default: just left of the
        note) to the point `to`, so the arrow never crosses the note's own words."""
        self.text(x, y, s, px, color=RED)
        if to:
            a = self.ax.annotate("", xy=to, xytext=frm or (x - 10, y),
                                 arrowprops=dict(arrowstyle="-|>", color=RED, lw=2, mutation_scale=18,
                                                 shrinkA=0, shrinkB=2, connectionstyle=f"arc3,rad={rad}"),
                                 zorder=7)
            sketchy(a.arrow_patch, 0.8)

    def title(self, s, sub, hl=None):
        self.text(190, 112, s, 64, bold=True)
        if hl:  # highlighter stroke behind part of the title: (x, width)
            self.highlight(hl[0], 120, hl[1], 46)
        self.text(194, 182, sub, 24, color=SOFT)

    def legend(self, x, y, items):
        for k, (label, color, dashed) in enumerate(items):
            xx = x + k * 330
            self.bar(xx, y - 10, 34, 20, color, dashed=dashed)
            self.text(xx + 46, y, label, 20)

    def save(self, name):
        p = OUT / f"{name}.png"
        self.fig.savefig(p, dpi=DPI, facecolor=BG)
        plt.close(self.fig)
        print("wrote", p)


# ---------------------------------------------------------------------------
# 1. the climb
# ---------------------------------------------------------------------------
def the_climb(rl):
    rows = [("M3: our GPT · 11M", "built from scratch", 28, None),
            ("M4: our GPT · 27M", "+ 1B tokens of English", 40.5, None),
            ("M3.5: Qwen 0.5B", "pretrained + LoRA", 66, 19.3),
            ("M5: Qwen 0.5B", "+ Spider, 146 databases", 70, 48.5),
            ("M6: Qwen Coder 1.5B", "code-pretrained + LoRA", 90, 64.1),
            ("M7: + reinforcement learning", "GRPO, reward = right rows",
             rl and rl["human"], rl and rl["spider"])]
    p = Page()
    p.title("From 28% to 90%", "my text-to-SQL model, milestone by milestone", hl=(560, 178))
    x0, scale, y0, rh = 690, 520, 318, 104
    p.legend(x0, 248, [("my hand-written questions", BLUE, False), ("never-seen databases", RED, False)])
    for i, (name, sub, a, b) in enumerate(rows):
        y = y0 + i * rh
        p.text(190, y, name, 27, bold=True)
        p.text(190, y + 33, sub, 19, color=SOFT)
        if a is None:  # RL still training
            p.bar(x0, y - 12, scale * 0.9, 30, BLUE, dashed=True)
            p.text(x0 + 24, y + 3, "training right now...", 21, color=SOFT)
            continue
        p.bar(x0, y - 13, scale * a / 100, 30, BLUE)
        p.text(x0 + scale * a / 100 + 12, y + 2, f"{a:g}%", 24, bold=True)
        if b is not None:
            p.bar(x0, y + 22, scale * b / 100, 20, RED, alpha=0.8)
            p.text(x0 + scale * b / 100 + 12, y + 32, f"{b:g}%", 19)
    # red pen
    p.note(1300, y0, "it learned sentence\nshapes, not English", to=(x0 + scale * 0.28 + 74, y0 + 2), rad=0.15)
    p.note(1300, y0 + 2 * rh, "a pretrained model\nknows English: +26", to=(x0 + scale * 0.66 + 70, y0 + 2 * rh + 2),
           rad=0.15)
    cx, cy = x0 + scale * 0.9 + 44, y0 + 4 * rh + 2
    p.circle(cx, cy, 104, 58)
    p.note(1330, y0 + 4 * rh - 30, "code-pretrained\nbase did this!", to=(cx + 52, cy - 8), rad=0.3)
    if rl is None:
        p.note(1300, y0 + 5 * rh + 2, "results soon")
    p.text(190, 952, "correct = the query returns the same rows as the reference answer", 19, color=SOFT)
    p.save("1_the_climb")


# ---------------------------------------------------------------------------
# 2. what each idea bought
# ---------------------------------------------------------------------------
def what_each_idea_bought(rl):
    rows = [("Bursty training data", "Chan 2022 · M1.5 · copying from the prompt", 13, 99.6),
            ("LoRA on a pretrained model", "Hu 2021 · M3.5 · unseen wording", 34, 94),
            ("Pretraining our own 27M", "M4 · hand-written questions", 28, 40.5),
            ("146 databases (Spider)", "Yu 2018 · M5 · never-seen databases", 20, 48.5),
            ("Execution voting", "M6 · never-seen databases, 0.5B", 48.5, 56.5),
            ("Code-pretrained base", "Qwen2.5-Coder · M6 · never-seen databases", 48.5, 64.1),
            ("Reinforcement learning", "GRPO, Shao 2024 · M7 · never-seen databases", 64.1, rl and rl["spider"])]
    p = Page()
    p.title("What each idea bought", "one change at a time, everything else kept the same")
    x0, scale, y0, rh = 720, 520, 300, 90
    p.legend(x0 - 260, 240, [("before", PENCIL, False), ("after", BLUE, False)])
    for i, (idea, sub, before, after) in enumerate(rows):
        y = y0 + i * rh
        p.text(190, y - 4, idea, 26, bold=True)
        p.text(190, y + 26, sub, 17, color=SOFT)
        if after is None:
            p.bar(x0, y - 15, scale * before / 100, 32, PENCIL)
            p.bar(x0 + scale * before / 100, y - 15, scale * 0.2, 32, BLUE, dashed=True)
            p.text(x0 + scale * (before + 20) / 100 + 14, y + 1, "?", 30, bold=True)
            continue
        p.bar(x0, y - 15, scale * after / 100, 32, BLUE)
        p.bar(x0, y - 15, scale * before / 100, 32, PENCIL, alpha=1)
        gain = after - before
        p.text(x0 + scale * after / 100 + 14, y + 1, f"+{gain:.0f}", 27, bold=True)
        p.text(x0 + scale * after / 100 + 92, y + 3, f"{before:g} to {after:g}%", 18, color=SOFT)
    # red pen
    p.circle(x0 + scale * 0.94 + 34, y0 + rh + 1, 78, 54)
    p.note(1330, y0 + rh + 78, "biggest jump\nof the project", to=(x0 + scale * 0.94 + 50, y0 + rh + 28), rad=-0.3)
    p.note(1190, y0 - 64, "no new architecture,\njust how the data is arranged", px=19,
           frm=(1182, y0 - 52), to=(x0 + scale * 0.996 - 6, y0 - 18), rad=0.3)
    p.note(1330, y0 + 4 * rh + 8, "no training at all:\nask 9 times, keep\nthe answer most agree on", px=19,
           frm=(1322, y0 + 4 * rh + 2), to=(x0 + scale * 0.565 + 210, y0 + 4 * rh + 2), rad=0)
    if rl is None:
        p.note(1330, y0 + 6 * rh, "training right now", to=(x0 + scale * 0.841 + 52, y0 + 6 * rh + 2), rad=0.2)
    p.save("2_what_each_idea_bought")


# ---------------------------------------------------------------------------
# 3. harder questions
# ---------------------------------------------------------------------------
def harder_questions(rl):
    rows = [(1, "Level 1", "one table: filter, sort", 60, 75),
            (2, "Level 2", "counting and grouping", 63, 80),
            (3, "Level 3", "one join", 34, 52),
            (4, "Level 4", "several joins or a nested query", 28, 38)]
    p = Page()
    p.title("Harder questions", "20 databases the model never saw in training")
    x0, scale, y0, rh = 690, 560, 320, 150
    items = [("Qwen 0.5B", PENCIL, False), ("Qwen Coder 1.5B", BLUE, False)]
    if rl:
        items.append(("+ RL", RED, False))
    p.legend(x0, 248, items)
    for i, (lvl, name, sub, a, b) in enumerate(rows):
        y = y0 + i * rh
        p.text(190, y + 8, name, 30, bold=True)
        p.text(190, y + 44, sub, 19, color=SOFT)
        vals = [(a, PENCIL), (b, BLUE)] + ([(rl["levels"][lvl], RED)] if rl else [])
        for j, (v, c) in enumerate(vals):
            yy = y - 12 + j * 40
            p.bar(x0, yy - 14, scale * v / 100, 28, c)
            p.text(x0 + scale * v / 100 + 12, yy + 1, f"{v:.0f}%", 22, bold=j == 1)
    # red pen
    p.note(1300, y0 + 2 * rh - 10, "+18 on joins:\nthe biggest gain", to=(x0 + scale * 0.52 + 72, y0 + 2 * rh + 28),
           rad=0.2)
    p.note(1300, y0 + 3 * rh + 14, "nested queries:\nstill the hard part", to=(x0 + scale * 0.38 + 72, y0 + 3 * rh + 28),
           rad=0.15)
    p.circle(x0 + scale * 0.80 + 40, y0 + rh + 28, 92, 50)
    p.note(1300, y0 + rh - 50, "4 out of 5 right\non grouping", to=(x0 + scale * 0.8 + 72, y0 + rh + 6), rad=0.3)
    p.text(190, 952, ("same training data for all three · " if rl else "same training data for both models · ") + "Spider dev, 1,034 questions", 19, color=SOFT)
    p.save("3_harder_questions")


# ---------------------------------------------------------------------------
# M1: a GPT learning SQL from scratch (valid SQL every 500 steps, from the run's own log and samples)
# ---------------------------------------------------------------------------
def learning_sql():
    run = RUNS_DIR / "pretrain" / "gpt2_sql"
    pts = [(r["step"], 100 * r["valid_sql"]) for r in map(json.loads, (run / "log.jsonl").read_text().splitlines())
           if "valid_sql" in r]
    noise = (run / "samples" / "000000.txt").read_text()[:44]
    p = Page()
    p.title("A GPT learning SQL", "11.5M parameters, written from scratch, trained on 180k SQL queries")
    x0, x1, yt, yb = 250, 1250, 300, 840
    X = lambda step: x0 + (x1 - x0) * step / 5000
    Y = lambda v: yb - (yb - yt) * v / 100
    p.ax.add_line(sketchy(matplotlib.lines.Line2D([x0, x1], [yb, yb], color=INK, lw=1.8, zorder=4)))
    p.ax.add_line(sketchy(matplotlib.lines.Line2D([x0, x0], [yb, yt - 20], color=INK, lw=1.8, zorder=4)))
    for v in (0, 50, 100):
        p.text(x0 - 16, Y(v), f"{v}%", 20, color=SOFT, ha="right")
    for st in (0, 1000, 2000, 3000, 4000, 5000):
        p.text(X(st), yb + 30, f"{st:,}", 20, color=SOFT, ha="center")
    p.text((x0 + x1) / 2, yb + 70, "training steps", 21, color=SOFT, ha="center")
    p.text(x0 - 16, yt - 50, "queries that run", 21, color=SOFT)
    xs, ys = [X(s_) for s_, _ in pts], [Y(v) for _, v in pts]
    p.ax.add_line(sketchy(matplotlib.lines.Line2D(xs, ys, color=BLUE, lw=3.2, zorder=5)))
    for x, y in zip(xs, ys):
        p.ax.add_patch(sketchy(Ellipse((x, y), 16, 16, facecolor=BLUE, edgecolor=INK, lw=1.4, zorder=6), 0.5))

    def card(x, y, w, h, head, body, color):
        p.ax.add_patch(sketchy(Rectangle((x, y), w, h, facecolor="#FFFFFF", edgecolor=INK, lw=1.6, zorder=5)))
        p.text(x + 18, y + 28, head, 21, bold=True)
        p.ax.text(x + 18, y + 58, body, fontsize=pt(17), family="DejaVu Sans Mono", color=color, va="top",
                  zorder=6, linespacing=1.4)

    # what it actually wrote, right under the point it belongs to
    card(420, 450, 440, 150, "step 500: real SQL", "SELECT name, price\nFROM products\nORDER BY name DESC", BLUE)
    card(420, 650, 440, 120, "step 0: random noise", noise[:22] + "\n" + noise[22:44] + " ...", SOFT)
    p.note(0, 0, "", to=(X(500) + 4, Y(91) + 14), frm=(430, 446), rad=-0.2)
    p.note(0, 0, "", to=(X(0) + 8, Y(0) - 12), frm=(414, 740), rad=-0.25)
    p.circle(X(500), Y(91), 60, 60)
    p.note(440, 392, "91% after only 500 steps", px=24, to=(X(500) + 30, Y(91) + 10), rad=0.1)
    p.note(960, 430, "final check: 98.6% of 500\nqueries it wrote ran,\n84% were brand new", px=22,
           frm=(1180, 386), to=(X(5000) - 6, Y(100) + 14), rad=0.3)
    p.text(190, 952, "about an hour on one free Kaggle GPU · a query counts if it runs on the shop database", 19,
           color=SOFT)
    p.save("m1_learning_sql")


# ---------------------------------------------------------------------------
# M1.5: in-context copying appears when related queries share a document (numbers: M1.5 report, section 1-2)
# ---------------------------------------------------------------------------
def in_context():
    ks = [0, 1, 2, 4, 8]
    single = [11.5, 11.3, 10.5, 9.8, 10.5]         # M1: one query per training document
    bursty = [12.6, 99.6, 99.6, 99.8, 99.4]        # 30% of documents hold 3-5 related queries
    split = [12.6, 12.2, 14.1, 12.2, 14.8]         # bursty model, examples split by <|endoftext|>
    p = Page()
    p.title("Learning from the prompt", "same 12M model, only the training data changed")
    x0, x1, yt, yb = 250, 1000, 300, 840
    X = lambda i: x0 + (x1 - x0) * i / 4
    Y = lambda v: yb - (yb - yt) * v / 100
    p.ax.add_line(sketchy(matplotlib.lines.Line2D([x0, x1 + 30], [yb, yb], color=INK, lw=1.8, zorder=4)))
    p.ax.add_line(sketchy(matplotlib.lines.Line2D([x0, x0], [yb, yt - 20], color=INK, lw=1.8, zorder=4)))
    for v in (0, 50, 100):
        p.text(x0 - 16, Y(v), f"{v}%", 20, color=SOFT, ha="right")
    for i, k in enumerate(ks):
        p.text(X(i), yb + 30, str(k), 21, color=SOFT, ha="center")
    p.text((x0 + x1) / 2, yb + 70, "examples in the prompt", 21, color=SOFT, ha="center")
    p.text(x0 - 16, yt - 50, "copies the city from the examples", 21, color=SOFT)
    for vals, color, dashed in ((single, PENCIL, False), (split, PENCIL, True), (bursty, BLUE, False)):
        line = matplotlib.lines.Line2D([X(i) for i in range(5)], [Y(v) for v in vals], color=color, lw=3.2,
                                       zorder=5, linestyle=(0, (6, 5)) if dashed else "-")
        p.ax.add_line(sketchy(line))
        for i, v in enumerate(vals):
            p.ax.add_patch(sketchy(Ellipse((X(i), Y(v)), 16, 16, facecolor=color, edgecolor=INK, lw=1.4,
                                           zorder=6), 0.5))
    p.text(X(4) + 30, Y(99.4), "bursty documents", 22, bold=True, color=BLUE)
    p.text(X(4) + 30, Y(16) - 14, "same, but examples split\ninto separate documents", 19, color=SOFT)
    p.text(X(4) + 30, Y(8) + 12, "one query per document", 19, color=SOFT)

    # what a bursty training document looks like
    p.ax.add_patch(sketchy(Rectangle((1080, 470), 470, 170, facecolor="#FFFFFF", edgecolor=INK, lw=1.6, zorder=5)))
    p.text(1098, 498, "a bursty training document", 21, bold=True)
    p.ax.text(1098, 528, "... WHERE city = 'Pokhara'\n... WHERE city = 'Pokhara'\n... WHERE city = 'Pokhara'",
              fontsize=pt(16), family="DejaVu Sans Mono", color=BLUE, va="top", zorder=6, linespacing=1.5)
    p.circle(X(1), Y(99.6), 56, 56)
    p.note(X(1) + 50, Y(99.6) + 110, "one example is enough: 99.6%", px=24, to=(X(1) + 10, Y(99.6) + 30),
           frm=(X(1) + 40, Y(99.6) + 100), rad=-0.2)
    p.note(X(0) + 120, Y(24), "no examples: a 1-in-8 guess", px=21, to=(X(0) + 10, Y(12.6) - 12), rad=0.3)
    p.text(190, 952, "Chan et al. 2022: in-context learning comes from how the training data is arranged", 19,
           color=SOFT)
    p.save("m15_in_context")


# ---------------------------------------------------------------------------
# M2: GPT-2 style vs LLaMA style, same size and data (numbers: M2 report, capstone table)
# ---------------------------------------------------------------------------
def llama():
    rows = [  # what, unit, GPT-2 style, LLaMA style, better
        ("Queries that run", "%", 98.7, 99.5, "high"),
        ("Steps to reach best loss", "steps", 1400, 1100, "low"),
        ("Step where in-context copying appears", "step", 700, 400, "low"),
        ("Memory for the KV cache", "MB", 72, 24, "low"),
        ("Training speed", "k tokens/s", 89, 67, "high"),
    ]
    p = Page()
    p.title("Upgrading to LLaMA", "same size, same data: GPT-2 style vs LLaMA style")
    x0, scale, y0, rh = 700, 480, 320, 124
    p.legend(x0, 248, [("GPT-2 style", PENCIL, False), ("LLaMA style", BLUE, False)])
    for i, (what, unit, a, b, better) in enumerate(rows):
        y = y0 + i * rh
        p.text(190, y + 4, what, 25, bold=True)
        p.text(190, y + 36, f"{'higher' if better == 'high' else 'lower'} is better", 18, color=SOFT)
        top = max(a, b)
        for j, (v, c) in enumerate(((a, PENCIL), (b, BLUE))):
            yy = y - 14 + j * 40
            p.bar(x0, yy - 14, scale * v / top, 28, c)
            label = f"{v:g}%" if unit == "%" else f"{v:,} {unit}" if unit != "step" else f"step {v}"
            p.text(x0 + scale * v / top + 12, yy + 1, label, 21, bold=j == 1)
    # red pen
    p.note(1300, y0 + 8, "same quality", px=22, to=(1262, y0 + 26), rad=0.2)
    p.note(1300, y0 + 1.5 * rh + 4, "RoPE did most of this:\nSQL is full of patterns at\nfixed distances", px=20,
           frm=(1292, y0 + 1.5 * rh - 16), to=(1200, y0 + rh + 30), rad=0.2)
    p.circle(x0 + scale * 24 / 72 + 62, y0 + 3 * rh + 26, 116, 52)
    p.note(1300, y0 + 3 * rh + 50, "3x less memory:\nkeys and values shared\nacross heads (GQA)", px=20,
           frm=(1292, y0 + 3 * rh + 44), to=(x0 + scale * 24 / 72 + 124, y0 + 3 * rh + 34), rad=0.1)
    p.note(1340, y0 + 4 * rh + 44, "the cost: slower in my\nplain PyTorch code", px=20,
           to=(1214, y0 + 4 * rh + 28), rad=0.2)
    p.save("m2_llama")


# ---------------------------------------------------------------------------
# M3: question -> SQL on one database; great on familiar wording, poor on real questions (M3 + M3.5 reports)
# ---------------------------------------------------------------------------
def shapes():
    rows = [("Worded like training", "held-out questions from the same templates", 97.7),
            ("A new kind of query", "templates mixed in new ways", 61),
            ("Known query, new wording", "phrasings it never trained on", 35),
            ("My own questions", "100 questions I wrote by hand", 28)]
    p = Page()
    p.title("My first question-to-SQL model", "11M parameters, one shop database, 31k generated question/SQL pairs")
    x0, scale, y0, rh = 690, 520, 300, 104
    for i, (name, sub, v) in enumerate(rows):
        y = y0 + i * rh
        p.text(190, y, name, 26, bold=True)
        p.text(190, y + 32, sub, 18, color=SOFT)
        p.bar(x0, y - 14, scale * v / 100, 32, BLUE if i < 3 else RED)
        p.text(x0 + scale * v / 100 + 12, y + 2, f"{v:g}%", 24, bold=True)
    p.note(1300, y0 - 10, "almost perfect on\nfamiliar sentences", px=21, to=(x0 + scale * 0.977 + 96, y0 + 2), rad=0.2)
    p.circle(x0 + scale * 0.28 + 44, y0 + 3 * rh + 2, 96, 56)
    p.note(1300, y0 + 2.7 * rh, "it learned sentence\nshapes, not English", px=22,
           to=(x0 + scale * 0.28 + 96, y0 + 3 * rh - 8), rad=0.2)

    # two real mistakes
    def mistake(y, q, sql, why):
        p.ax.add_patch(sketchy(Rectangle((190, y), 1360, 96, facecolor="#FFFFFF", edgecolor=INK, lw=1.6, zorder=5)))
        p.text(212, y + 28, q, 22, bold=True)
        p.ax.text(212, y + 66, sql, fontsize=pt(16), family="DejaVu Sans Mono", color=SOFT, va="center", zorder=6)
        p.text(1530, y + 48, why, 22, color=RED, ha="right")

    mistake(726, "\"average salary in IT\"", "SELECT AVG(salary) FROM employees WHERE city = 'IT'", "IT is a city?!")
    mistake(840, "\"How many employees work in the IT department?\"",
            "SELECT e.name FROM employees e JOIN departments d ... WHERE d.name = 'IT'", "listed, didn't count")
    p.save("m3_shapes")


# ---------------------------------------------------------------------------
# M3.5 + M4: English is the bottleneck; same 31k fine-tuning pairs, different pretraining (M4 report results table)
# ---------------------------------------------------------------------------
def english():
    rows = [("M3: our 11M", "no English, only SQL", 35.1, 29),
            ("Our own 27M", "1B tokens of English (+ SQL)", 66.6, 40.5),
            ("SmolLM2 135M", "2 trillion tokens", 90.7, 42),
            ("SmolLM2 360M", "4 trillion tokens", 92.3, 52),
            ("Qwen2.5 0.5B", "18 trillion tokens", 94, 66)]
    p = Page()
    p.title("The missing piece was English", "same 31k question/SQL pairs for every model; only the pretraining differs")
    x0, scale, y0, rh = 690, 520, 320, 116
    p.legend(x0, 250, [("known query, new wording", BLUE, False), ("my own questions", RED, False)])
    for i, (name, sub, a, b) in enumerate(rows):
        y = y0 + i * rh
        p.text(190, y + 4, name, 26, bold=True)
        p.text(190, y + 36, sub, 19, color=SOFT)
        p.bar(x0, y - 16, scale * a / 100, 28, BLUE)
        p.text(x0 + scale * a / 100 + 12, y - 2, f"{a:g}%", 21)
        p.bar(x0, y + 18, scale * b / 100, 28, RED, alpha=0.85)
        p.text(x0 + scale * b / 100 + 12, y + 32, f"{b:g}%", 23, bold=True)
    p.circle(x0 + scale * 0.405 + 48, y0 + rh + 36, 108, 42)
    p.note(1300, y0 + rh + 40, "my own pretraining:\n+12 on real questions", px=21,
           frm=(1292, y0 + rh + 36), to=(x0 + scale * 0.405 + 106, y0 + rh + 36), rad=0)
    p.note(1300, y0 + 4 * rh + 50, "the rest of the gap\nis scale: 18,000x more\npretraining text", px=21,
           frm=(1292, y0 + 4 * rh + 40), to=(x0 + scale * 0.66 + 84, y0 + 4 * rh + 34), rad=0)
    p.text(190, 952, "LoRA (Hu 2021): train small add-on matrices, keep the big model frozen", 19, color=SOFT)
    p.save("m4_english")


# ---------------------------------------------------------------------------
# M5: training on Spider's 146 databases (M5 report results table; Qwen2.5-0.5B + LoRA)
# ---------------------------------------------------------------------------
def any_database():
    rows = [("No training", "Qwen 0.5B as it comes", 20.5, 30),
            ("Trained on my shop only", "the Step 5 model", 19.3, 66),
            ("Trained on Spider only", "146 databases, 8.7k questions", 46.5, 48),
            ("Spider + my shop", "both, mixed half and half", 48.5, 70)]
    p = Page()
    p.title("Any database, not just mine", "the schema goes in the prompt; Qwen 0.5B + LoRA")
    x0, scale, y0, rh = 690, 520, 320, 112
    p.legend(x0, 250, [("20 databases it never saw", BLUE, False), ("my own questions (shop)", RED, False)])
    for i, (name, sub, a, b) in enumerate(rows):
        y = y0 + i * rh
        p.text(190, y + 4, name, 26, bold=True)
        p.text(190, y + 36, sub, 19, color=SOFT)
        p.bar(x0, y - 16, scale * a / 100, 28, BLUE)
        p.text(x0 + scale * a / 100 + 12, y - 2, f"{a:g}%", 23, bold=True)
        p.bar(x0, y + 18, scale * b / 100, 28, RED, alpha=0.85)
        p.text(x0 + scale * b / 100 + 12, y + 32, f"{b:g}%", 21)
    p.note(1300, y0 + rh - 6, "one database teaches\nnothing about others", px=21,
           to=(x0 + scale * 0.193 + 76, y0 + rh - 2), rad=0)
    p.note(1300, y0 + 2 * rh + 34, "forgot my shop:\n66 down to 48", px=21, frm=(1292, y0 + 2 * rh + 34),
           to=(x0 + scale * 0.48 + 62, y0 + 2 * rh + 32), rad=0)
    p.circle(x0 + scale * 0.485 + 44, y0 + 3 * rh - 2, 100, 44)
    p.note(1300, y0 + 3 * rh + 20, "mixing kept both", px=23, frm=(1292, y0 + 3 * rh + 10),
           to=(x0 + scale * 0.70 + 66, y0 + 3 * rh + 30), rad=0)

    # what it still gets wrong on a new database (pets_1, read by hand)
    p.ax.add_patch(sketchy(Rectangle((190, 790), 1360, 120, facecolor="#FFFFFF", edgecolor=INK, lw=1.6, zorder=5)))
    p.text(212, 818, "what still goes wrong on a new database", 22, bold=True)
    p.ax.text(212, 858, "schema says  PetType      model writes  pet_type\ndata holds   'dog'        model writes  'Dog'",
              fontsize=pt(16), family="DejaVu Sans Mono", color=SOFT, va="center", zorder=6, linespacing=1.6)
    p.text(1530, 858, "it guesses names\nand values", 22, color=RED, ha="right")
    p.save("m5_any_database")


# ---------------------------------------------------------------------------
# M6: code-pretrained bases + execution voting, on never-seen databases (eval.json of each run)
# ---------------------------------------------------------------------------
def coder_voting():
    rows = [("Qwen 0.5B", "Spider dev", 48.5, 56.5),
            ("Qwen Coder 1.5B", "Spider dev", 64.1, 67.1),
            ("Qwen Coder 3B", "Spider dev", 67.6, 71.0),
            ("Qwen Coder 1.5B", "official Spider test, 2,147 untouched questions", 64.6, 69.6)]
    p = Page()
    p.title("Bigger, code-trained, and asking 9 times", "databases the model never saw in training")
    x0, scale, y0, rh = 690, 520, 320, 112
    p.legend(x0, 250, [("one answer", PENCIL, False), ("best of 9, by vote", BLUE, False)])
    for i, (name, sub, a, b) in enumerate(rows):
        y = y0 + i * rh + (24 if i == 3 else 0)
        if i == 3:
            p.ax.plot([190, 1550], [y - 52, y - 52], color=SOFT, lw=1.2, linestyle=(0, (4, 4)), zorder=2)
        p.text(190, y + 4, name, 26, bold=True)
        p.text(190, y + 36, sub, 18, color=SOFT)
        p.bar(x0, y - 16, scale * a / 100, 28, PENCIL)
        p.text(x0 + scale * a / 100 + 12, y - 2, f"{a:g}%", 21)
        p.bar(x0, y + 18, scale * b / 100, 28, BLUE)
        p.text(x0 + scale * b / 100 + 12, y + 32, f"{b:g}%", 23, bold=True)
    p.note(1300, y0 - 4, "code-pretrained 1.5B:\n+16 over the 0.5B", px=21,
           frm=(1292, y0 + 6), to=(x0 + scale * 0.641 + 76, y0 + rh - 2), rad=-0.2)
    p.circle(x0 + scale * 0.671 + 48, y0 + rh + 32, 106, 46)
    p.note(1300, y0 + 1.6 * rh + 16, "the one I kept: same as\nthe 3B on my questions,\ntwice as fast", px=20,
           frm=(1292, y0 + 1.6 * rh + 4), to=(x0 + scale * 0.671 + 104, y0 + rh + 32), rad=0.2)
    p.note(1300, y0 + 3 * rh + 50, "untouched test set,\nsame score: no\noverfitting", px=20,
           frm=(1292, y0 + 3 * rh + 46), to=(x0 + scale * 0.696 + 86, y0 + 3 * rh + 56), rad=0)

    # how voting works
    p.ax.add_patch(sketchy(Rectangle((190, 838), 1360, 86, facecolor="#FFFFFF", edgecolor=INK, lw=1.6, zorder=5)))
    p.text(212, 866, "how voting works", 22, bold=True)
    p.text(212, 900, "write 9 queries, run them all, group the ones that return the same rows, keep the biggest group",
           19, color=SOFT)
    p.save("m6_coder_voting")


def rl_gain():
    rows = [("Spider test, one answer", "2,147 untouched questions", 64.6, 69.0),
            ("Spider test, best of 9", "same questions, with voting", 69.6, 70.9),
            ("Spider dev, one answer", "1,034 questions, 20 new databases", 64.1, 67.9),
            ("My 100 questions", "the shop database it was trained on", 90, 85)]
    p = Page()
    p.title("Rewarding the right rows", "Qwen Coder 1.5B, before and after reinforcement learning (GRPO)")
    x0, scale, y0, rh = 690, 520, 320, 112
    p.legend(x0, 250, [("before RL", PENCIL, False), ("after RL", BLUE, False)])
    for i, (name, sub, a, b) in enumerate(rows):
        y = y0 + i * rh + (24 if i == 3 else 0)
        if i == 3:
            p.ax.plot([190, 1550], [y - 52, y - 52], color=SOFT, lw=1.2, linestyle=(0, (4, 4)), zorder=2)
        p.text(190, y + 4, name, 26, bold=True)
        p.text(190, y + 36, sub, 18, color=SOFT)
        p.bar(x0, y - 16, scale * a / 100, 28, PENCIL)
        p.text(x0 + scale * a / 100 + 12, y - 2, f"{a:g}%", 21)
        p.bar(x0, y + 18, scale * b / 100, 28, BLUE)
        p.text(x0 + scale * b / 100 + 12, y + 32, f"{b:.1f}%", 23, bold=True)
    p.circle(x0 + scale * 0.69 + 44, y0 + 36, 92, 40)
    p.note(1300, y0 - 10, "+4.4 on questions\nI never touched", px=21,
           frm=(1292, y0 - 2), to=(x0 + scale * 0.69 + 104, y0 + 26), rad=-0.2)
    p.note(1300, y0 + rh + 30, "one answer after RL is\nalmost as good as 9\nanswers before it", px=20,
           frm=(1292, y0 + rh + 20), to=(x0 + scale * 0.696 + 86, y0 + rh - 2), rad=0.2)
    p.note(1300, y0 + 3 * rh + 50, "the cost: -5 on the\none database it\nwas trained on", px=20,
           frm=(1292, y0 + 3 * rh + 46), to=(x0 + scale * 0.85 + 76, y0 + 3 * rh + 56), rad=0)

    # how GRPO works
    p.ax.add_patch(sketchy(Rectangle((190, 838), 1360, 86, facecolor="#FFFFFF", edgecolor=INK, lw=1.6, zorder=5)))
    p.text(212, 866, "how it learns", 22, bold=True)
    p.text(212, 900, "write 8 answers per question, run them, reward the ones that return the right rows, nudge towards them",
           19, color=SOFT)
    p.save("m7_rl")


def thumbnail():
    """Cover image: the project as a pipeline, one box per milestone."""
    stages = [("GPT from\nscratch", "11M · M1-M3"), ("+ English\npretraining", "27M · M4"),
              ("Qwen\n+ LoRA", "0.5B · M3.5"), ("146\ndatabases", "Spider · M5"),
              ("Code model\n+ voting", "1.5B · M6"), ("Reinforcement\nlearning", "GRPO · M7")]
    p = Page(1600, 840)
    p.text(190, 118, "nanoSQL", 84, bold=True)
    p.highlight(336, 132, 180, 40)
    p.text(194, 196, "plain English in, SQL out: a language model built one paper at a time", 26, color=SOFT)
    x0, y0, bw, bh, gap = 196, 330, 192, 150, 34
    for i, (name, sub) in enumerate(stages):
        x = x0 + i * (bw + gap)
        tint = PENCIL if i < 2 else BLUE
        p.ax.add_patch(sketchy(Rectangle((x, y0), bw, bh, facecolor=tint, alpha=0.18 if i < 5 else 0.35,
                                         edgecolor="none", zorder=3), 0.6))
        p.ax.add_patch(sketchy(Rectangle((x, y0), bw, bh, fill=False, edgecolor=INK, lw=2.2 if i == 5 else 1.6,
                                         zorder=4)))
        p.text(x + bw / 2, y0 + 62, name, 25, bold=True, ha="center")
        p.text(x + bw / 2, y0 + 124, sub, 18, color=SOFT, ha="center")
        if i:
            a = p.ax.annotate("", xy=(x - 3, y0 + bh / 2), xytext=(x - gap + 3, y0 + bh / 2),
                              arrowprops=dict(arrowstyle="-|>", color=INK, lw=2, mutation_scale=16, shrinkA=0,
                                              shrinkB=0), zorder=5)
            sketchy(a.arrow_patch, 0.5)
    # brackets: what was built vs what was borrowed
    for (a, b, label) in [(0, 1, "built from scratch: to learn"), (2, 5, "pretrained + fine-tuned: to scale")]:
        xa, xb, yb = x0 + a * (bw + gap), x0 + b * (bw + gap) + bw, y0 + bh + 34
        p.ax.plot([xa, xa, xb, xb], [yb - 12, yb, yb, yb - 12], color=SOFT, lw=1.6, zorder=4)
        p.text((xa + xb) / 2, yb + 30, label, 21, color=SOFT, ha="center")
    xl = x0 + 5 * (bw + gap) + bw / 2
    p.circle(xl + 4, y0 + bh / 2, bw + 34, bh + 30, angle=-3)
    p.note(1090, 268, "69% right on databases it never saw", px=24, frm=(1450, 278), to=(xl + 40, y0 - 18), rad=-0.3)
    yq = 748
    p.text(196, yq, "how many sales were paid with esewa?", 24)
    a = p.ax.annotate("", xy=(686, yq + 2), xytext=(624, yq + 2), zorder=5,
                      arrowprops=dict(arrowstyle="-|>", color=INK, lw=2, mutation_scale=16, shrinkA=0, shrinkB=0))
    sketchy(a.arrow_patch, 0.5)
    p.text(702, yq, "SELECT COUNT(*) FROM sale WHERE payment = 'esewa'", 20, color=BLUE, family="monospace")
    p.save("0_thumbnail")


def main():
    thumbnail()
    rl_gain()
    coder_voting()
    learning_sql()
    in_context()
    llama()
    shapes()
    english()
    any_database()
    rl = rl_result()
    print("RL result:", rl or "not yet: drawing the M7 rows as 'running'")
    the_climb(rl)
    what_each_idea_bought(rl)
    harder_questions(rl)


if __name__ == "__main__":
    main()
