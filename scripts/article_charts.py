"""Animated bar charts for the write-up: bars grow row by row, numbers count up, the last frame holds.

    python scripts/article_charts.py          # -> artifacts/article/<name>.gif, .mp4 and _final.png

Fonts (artifacts/article/fonts/, from Google Fonts, OFL): Archivo Black for titles and row names, IBM Plex Mono for
numbers and notes. Numbers are copied from the milestone reports.
"""

import shutil
import subprocess
import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Rectangle
from PIL import Image

from nanosql.paths import ARTIFACTS

OUT = ARTIFACTS / "article"
FONTS = OUT / "fonts"
W, H, DPI, FPS, HOLD_MS = 1600, 1000, 100, 25, 3500

# palette: cool paper, ink, nanoSQL teal for the result that matters, slate for everything else
PAPER, INK, GRAPHITE, RULE = "#F3F5F7", "#14161A", "#5B6270", "#C9D0D8"
TEAL, TEAL_WASH, SLATE, STICKER = "#0B6E66", "#D3ECE8", "#7F8FA6", "#14161A"

for f in FONTS.glob("*.ttf"):
    font_manager.fontManager.addfont(str(f))
TITLE = {"family": "Archivo Black"}
MONO = {"family": "IBM Plex Mono", "weight": "medium"}
MONO_B = {"family": "IBM Plex Mono", "weight": "bold"}


def pt(px):
    """Font size in points for a size in pixels (matplotlib sizes text in points)."""
    return px * 72 / DPI


def ease(t):
    t = min(1.0, max(0.0, t))
    return 1 - (1 - t) ** 3


class Canvas:
    """Pixel coordinates, y pointing down, like a screen."""

    def __init__(self):
        self.fig = plt.figure(figsize=(W / DPI, H / DPI), dpi=DPI, facecolor=PAPER)
        self.ax = self.fig.add_axes([0, 0, 1, 1])
        self.ax.set_xlim(0, W)
        self.ax.set_ylim(H, 0)
        self.ax.axis("off")

    def box(self, x, y, w, h, fill, shadow=6, lw=3, edge=INK):
        if w <= 0:
            return
        if shadow:
            self.ax.add_patch(Rectangle((x + shadow, y + shadow), w, h, facecolor=INK, edgecolor="none"))
        self.ax.add_patch(Rectangle((x, y), w, h, facecolor=fill, edgecolor=edge, linewidth=lw * 72 / DPI))

    def text(self, x, y, s, px, font, color=INK, ha="left", va="center", **kw):
        self.ax.text(x, y, s, fontsize=pt(px), color=color, ha=ha, va=va, **font, **kw)

    def frame(self) -> Image.Image:
        self.fig.canvas.draw()
        img = Image.frombuffer("RGBA", self.fig.canvas.get_width_height(), self.fig.canvas.buffer_rgba())
        return img.convert("RGB")

    def clear(self):
        self.ax.cla()
        self.ax.set_xlim(0, W)
        self.ax.set_ylim(H, 0)
        self.ax.axis("off")


def header(c, sticker, title):
    c.text(0, 0, "", 10, MONO)
    sw = 24 + len(sticker) * 13.2
    c.box(90, 62, sw, 46, STICKER, shadow=5)
    c.text(90 + sw / 2, 85, sticker, 20, MONO_B, color="#FFFFFF", ha="center")
    c.text(88, 168, title, 66, TITLE)


def note(c, s, y=900):
    c.box(90, y, W - 180, 58, "#FFFFFF", shadow=6)
    c.text(W / 2, y + 29, s, 19, MONO, ha="center")


def axis(c, x0, scale, y_top, y_bot, ticks=(0, 50, 100)):
    for t in ticks:
        x = x0 + scale * t / 100
        c.ax.plot([x, x], [y_top, y_bot], color=RULE, linewidth=1.2, zorder=0)
        c.text(x, y_top - 16, f"{t}%", 16, MONO, color=GRAPHITE, ha="center")


def fmt(v, final):
    return f"{v:.1f}%" if final % 1 else f"{v:.0f}%"


# ---------------------------------------------------------------------------
# 1. the climb: every milestone on the two tests that span the project
# ---------------------------------------------------------------------------
CLIMB = [  # name, what changed, hand-written (Ankit's 100), never-seen databases (Spider dev)
    ("M3 · OUR GPT, 11M", "built from scratch", 28, None),
    ("M4 · OUR GPT, 27M", "+ 1B tokens of English", 40.5, None),
    ("M3.5 · QWEN 0.5B", "pretrained + LoRA, same data", 66, 19.3),
    ("M5 · QWEN 0.5B", "+ Spider: 146 databases", 70, 48.5),
    ("M6 · QWEN CODER 1.5B", "code-pretrained + LoRA", 90, 64.1),
]


def draw_climb(c, t):
    header(c, "TEXT-TO-SQL, BUILT FROM SCRATCH", "FROM 28% TO 90%")
    x1, x2, scale, y0, rh = 590, 1070, 340, 330, 106
    c.text(x1, 234, "Hand-written questions", 21, MONO_B)
    c.text(x1, 261, "shop database", 18, MONO, color=GRAPHITE)
    c.text(x2, 234, "Never-seen databases", 21, MONO_B)
    c.text(x2, 261, "20 Spider databases", 18, MONO, color=GRAPHITE)
    last = len(CLIMB) - 1
    c.box(70, y0 + last * rh - 8, W - 140, rh - 6, TEAL_WASH, shadow=7)
    axis(c, x1, scale, y0 - 6, y0 + len(CLIMB) * rh - 14, ticks=(0, 50, 100))
    axis(c, x2, scale, y0 - 6, y0 + len(CLIMB) * rh - 14, ticks=(0, 50, 100))
    for i, (name, sub, a, b) in enumerate(CLIMB):
        y = y0 + i * rh + 38
        c.text(96, y - 14, name, 25, TITLE)
        c.text(96, y + 20, sub, 17, MONO, color=GRAPHITE)
        color = TEAL if i == last else SLATE
        for x0, v, delay in ((x1, a, 0.0), (x2, b, 0.18)):
            if v is None:
                c.text(x0 + 4, y + 2, "not tested", 18, MONO, color=GRAPHITE)
                continue
            p = ease((t - 0.25 - 0.38 * i - delay) / 0.8)
            w = scale * v / 100 * p
            c.box(x0, y - 22, w, 46, color, shadow=6)
            if p > 0:
                c.text(x0 + w + 16, y + 1, fmt(v * p, v), 27, MONO_B)
    note(c, "Correct = returns the same rows as the reference query. Never-seen = databases kept out of training.")
    return 0.25 + 0.38 * last + 0.18 + 0.8


# ---------------------------------------------------------------------------
# 2. what each idea bought: one change, before -> after
# ---------------------------------------------------------------------------
IDEAS = [  # idea, paper / milestone, measured on, before, after
    ("BURSTY TRAINING DATA", "Chan 2022 · M1.5", "copying from the prompt", 13, 99.6),
    ("LORA ON A PRETRAINED MODEL", "Hu 2021 · M3.5", "questions in unseen wording", 34, 94),
    ("PRETRAINING OUR OWN 27M", "GPT-style pretraining · M4", "hand-written questions", 28, 40.5),
    ("146 DATABASES (SPIDER)", "Yu 2018 · M5", "never-seen databases", 20, 48.5),
    ("EXECUTION VOTING", "self-consistency · M6", "never-seen databases", 48.5, 56.5),
    ("CODE-PRETRAINED BASE", "Qwen2.5-Coder · M6", "never-seen databases", 48.5, 64.1),
]
HIGHLIGHT = 1  # the biggest single jump


def draw_ideas(c, t):
    header(c, "ONE PAPER AT A TIME", "WHAT EACH IDEA BOUGHT")
    x0, scale, y0, rh = 700, 560, 300, 96
    c.box(x0, 236, 26, 22, RULE, shadow=3, lw=2)
    c.text(x0 + 38, 247, "before", 18, MONO)
    c.box(x0 + 150, 236, 26, 22, SLATE, shadow=3, lw=2)
    c.text(x0 + 188, 247, "after", 18, MONO)
    c.box(70, y0 + HIGHLIGHT * rh - 6, W - 140, rh - 8, TEAL_WASH, shadow=7)
    axis(c, x0, scale, y0 - 2, y0 + len(IDEAS) * rh - 16)
    for i, (idea, paper, on, before, after) in enumerate(IDEAS):
        y = y0 + i * rh + 40
        c.text(96, y - 16, idea, 23, TITLE)
        c.text(96, y + 16, f"{paper} · {on}", 15.5, MONO, color=GRAPHITE)
        p0 = ease((t - 0.2 - 0.3 * i) / 0.4)
        p1 = ease((t - 0.55 - 0.3 * i) / 0.8)
        color = TEAL if i == HIGHLIGHT else SLATE
        wa = scale * (before + (after - before) * p1) / 100 * (1 if p0 >= 1 else 0)
        c.box(x0, y - 20, wa, 42, color, shadow=6)
        c.box(x0, y - 20, scale * before / 100 * p0, 42, RULE, shadow=0 if wa else 6)
        if p1 > 0:
            gain = (after - before) * p1
            c.text(x0 + wa + 16, y + 1, f"+{gain:.0f}", 27, MONO_B)
            c.text(x0 + wa + 16 + 18 * (len(f"+{gain:.0f}") + 0.6), y + 3, f"{before:g} → {before + gain:.1f}%"
                   if after % 1 else f"{before:g} → {before + gain:.0f}%", 16, MONO, color=GRAPHITE)
    note(c, "Each row changes one thing and keeps the rest fixed. Execution accuracy, %.")
    return 0.55 + 0.3 * (len(IDEAS) - 1) + 0.8


# ---------------------------------------------------------------------------
# 3. harder questions: where the bigger code model gains
# ---------------------------------------------------------------------------
LEVELS = [  # level, what it needs, Qwen 0.5B, Coder 1.5B (Spider dev, by our difficulty level)
    ("LEVEL 1", "one table: filter, sort", 60, 75),
    ("LEVEL 2", "counting and grouping", 63, 80),
    ("LEVEL 3", "one join", 34, 52),
    ("LEVEL 4", "several joins or a nested query", 28, 38),
]


def draw_levels(c, t):
    header(c, "20 NEVER-SEEN DATABASES", "HARDER QUESTIONS")
    x0, scale, y0, rh = 640, 700, 330, 132
    c.box(x0, 236, 26, 22, SLATE, shadow=3, lw=2)
    c.text(x0 + 38, 247, "Qwen 0.5B", 18, MONO)
    c.box(x0 + 200, 236, 26, 22, TEAL, shadow=3, lw=2)
    c.text(x0 + 238, 247, "Qwen Coder 1.5B", 18, MONO)
    axis(c, x0, scale, y0 - 6, y0 + len(LEVELS) * rh - 20)
    gx = x0 + scale + 150
    c.text(gx, y0 - 22, "gain", 16, MONO, color=GRAPHITE, ha="right")
    for i, (lvl, sub, a, b) in enumerate(LEVELS):
        y = y0 + i * rh + 30
        c.text(96, y + 4, lvl, 27, TITLE)
        c.text(96, y + 40, sub, 17, MONO, color=GRAPHITE)
        for j, (v, color) in enumerate(((a, SLATE), (b, TEAL))):
            p = ease((t - 0.25 - 0.35 * i - 0.3 * j) / 0.8)
            w = scale * v / 100 * p
            yy = y - 6 + j * 50
            c.box(x0, yy - 19, w, 38, color, shadow=5)
            if p > 0:
                c.text(x0 + w + 14, yy + 1, fmt(v * p, v), 24, MONO_B)
        p = ease((t - 0.25 - 0.35 * i - 0.3 - 0.8) / 0.3)
        if p > 0:
            c.text(gx, y + 44, f"+{(b - a) * p:.0f}", 26, MONO_B, color=TEAL, ha="right")
    note(c, "Same training data for both models. Spider dev, 1,034 questions, execution accuracy.")
    return 0.25 + 0.35 * (len(LEVELS) - 1) + 0.3 + 0.8 + 0.3


# ---------------------------------------------------------------------------
def render(name, draw):
    c = Canvas()
    end = draw(c, 0.0)
    n = int(end * FPS) + 2
    frames = []
    for k in range(n):
        c.clear()
        draw(c, k / FPS)
        frames.append(c.frame())
    frames[-1].save(OUT / f"{name}_final.png")
    pal = frames[-1].quantize(colors=64, method=Image.Quantize.MEDIANCUT)
    gif = [f.quantize(palette=pal, dither=Image.Dither.NONE) for f in frames]
    gif[0].save(OUT / f"{name}.gif", save_all=True, append_images=gif[1:], loop=0, optimize=True,
                duration=[1000 // FPS] * (n - 1) + [HOLD_MS])
    if shutil.which("ffmpeg"):  # MP4 for LinkedIn (it doesn't loop GIFs in posts)
        with tempfile.TemporaryDirectory() as d:
            hold = HOLD_MS * FPS // 1000
            for k, f in enumerate(frames + [frames[-1]] * hold):
                f.save(f"{d}/{k:04d}.png")
            subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(FPS), "-i", f"{d}/%04d.png",
                            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", str(OUT / f"{name}.mp4")],
                           check=True)
    plt.close(c.fig)
    size = (OUT / f"{name}.gif").stat().st_size / 1e6
    print(f"{name}: {n} frames, gif {size:.1f} MB")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for name, draw in (("1_the_climb", draw_climb), ("2_what_each_idea_bought", draw_ideas),
                       ("3_harder_questions", draw_levels)):
        render(name, draw)


if __name__ == "__main__":
    main()
