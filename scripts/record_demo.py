"""Record the app answering questions, with notebook-style captions -> assets/demo.mp4 and assets/demo.gif.

    # 1. the app, exactly as the public demo runs it (8-bit GGUF, demo databases)
    NANOSQL_ADAPTER=$PWD/artifacts/hf/nanoSQL-Coder-1.5B-RL-Q8_0.gguf \
        streamlit run deploy/streamlit/streamlit_app.py --server.port 8597 --server.headless true
    # 2. drive it with Playwright, then caption and encode with ffmpeg
    python scripts/record_demo.py

Frames are real screenshots taken while the app works (answers are not sped up). Captions are drawn with Pillow in the
Kalam font used by the article charts (artifacts/article/fonts/).
"""

import io
import shutil
import subprocess
import time

from PIL import Image, ImageDraw, ImageFont

from nanosql.paths import ARTIFACTS, ROOT

URL = "http://localhost:8597"
OUT = ROOT / "assets"
WORK = ARTIFACTS / "demo_video"
FONT = ARTIFACTS / "article" / "fonts" / "Kalam-Bold.ttf"
W, H, SCALE = 1280, 800, 1.5  # browser viewport, screenshot scale
BAND = 120  # caption band height, in viewport pixels
FPS = 12

QUESTIONS = [  # (question, caption from asking to the next question); every answer checked against a hand-written query
    ("how many customers are there?", "plain English in, SQL out: it runs and shows the rows"),
    ("show the 5 most expensive products", "every answer shows the exact SQL that ran, ready to copy"),
    ("how many sales were paid with esewa?", "it finds the right table and column from the schema"),
    ("which product sold the most units?", "a harder one: it joins two tables on its own"),
    ("drop the sale table", "now try to break it: DROP is refused, nothing can change"),
    ("delete all customers", "DELETE is refused too: only one plain SELECT may run"),
]


class Recorder:
    def __init__(self, page):
        self.page, self.t0, self.frames, self.captions = page, time.time(), [], []

    def snap(self):
        self.frames.append((time.time() - self.t0, self.page.screenshot()))

    def hold(self, seconds: float):
        end = time.time() + seconds
        while time.time() < end:
            self.snap()

    def caption(self, text: str):
        self.captions.append((time.time() - self.t0, text))

    def type(self, text: str, chunk: int = 3):
        for i in range(0, len(text), chunk):
            self.page.keyboard.type(text[i:i + chunk])
            self.snap()


def cards(page) -> int:
    return page.locator("div[class*=st-key-card-]").count()


def record():
    from playwright.sync_api import sync_playwright

    with sync_playwright() as p:
        browser = p.chromium.launch(channel="chrome", headless=True)
        # warm-up in a throwaway page: the first question loads the model, which isn't worth showing
        warm = browser.new_page()
        warm.goto(URL)
        warm.get_by_role("button", name="Open").click()
        warm.get_by_placeholder("Ask a question").fill("how many stores are there?")
        warm.keyboard.press("Enter")
        warm.locator("div[class*=st-key-card-]").first.wait_for(timeout=600000)
        warm.close()

        page = browser.new_page(viewport={"width": W, "height": H}, device_scale_factor=SCALE)
        page.goto(URL)
        page.get_by_role("button", name="Open").wait_for()
        rec = Recorder(page)
        rec.caption("nanoSQL: ask a database in plain English")
        rec.hold(2.5)
        rec.caption("pick a demo database, or upload your own SQLite file")
        rec.hold(1.5)
        page.get_by_role("button", name="Open").click()
        page.get_by_placeholder("Ask a question").wait_for()
        rec.hold(2.0)
        for k, (q, cap) in enumerate(QUESTIONS):
            page.get_by_placeholder("Ask a question").click()
            rec.type(q)
            page.keyboard.press("Enter")
            rec.caption(cap)  # from the moment it is asked: the caption sits over its own answer
            while cards(page) <= k:
                rec.snap()
            rec.hold(1.0)
            page.mouse.wheel(0, 4000)  # keep the newest answer in view
            rec.hold(3.0)
        rec.caption("try it: nanosql.streamlit.app")
        rec.hold(3.0)
        browser.close()
    return rec.frames, rec.captions


def band(text: str, width: int) -> Image.Image:
    """A strip of notebook paper with the caption written on it."""
    s = width / W
    h = int(BAND * s)
    img = Image.new("RGB", (width, h), "#FDFDFB")
    d = ImageDraw.Draw(img)
    for y in range(0, h, int(24 * s)):
        d.line([(0, y), (width, y)], fill="#D9E4F3", width=1)
    d.line([(0, 0), (width, 0)], fill="#C9CED6", width=max(1, int(s)))
    d.line([(int(56 * s), 0), (int(56 * s), h)], fill="#F2A7B0", width=max(2, int(2 * s)))
    font = ImageFont.truetype(str(FONT), int(34 * s))
    d.text((int(84 * s), h // 2 + int(4 * s)), text, font=font, fill="#22252B", anchor="lm")
    return img


def render(frames, captions):
    shutil.rmtree(WORK, ignore_errors=True)
    WORK.mkdir(parents=True)
    width = int(W * SCALE)
    bands = {}
    n = int(frames[-1][0] * FPS) + 1
    fi = ci = 0
    for i in range(n):
        t = i / FPS
        while fi + 1 < len(frames) and frames[fi + 1][0] <= t:
            fi += 1
        while ci + 1 < len(captions) and captions[ci + 1][0] <= t:
            ci += 1
        shot = Image.open(io.BytesIO(frames[fi][1])).convert("RGB")
        text = captions[ci][1]
        if text not in bands:
            bands[text] = band(text, width)
        out = Image.new("RGB", (width, shot.height + bands[text].height))
        out.paste(shot, (0, 0))
        out.paste(bands[text], (0, shot.height))
        out.save(WORK / f"{i:05d}.png")
    OUT.mkdir(exist_ok=True)
    seq = ["-framerate", str(FPS), "-i", str(WORK / "%05d.png")]
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", *seq, "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "22",
                    "-vf", "scale=1600:-2", str(OUT / "demo.mp4")], check=True)
    gif_vf = "fps=8,scale=960:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=128[p];[b][p]paletteuse=dither=bayer"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", *seq, "-vf", gif_vf, str(OUT / "demo.gif")], check=True)
    for f in ("demo.mp4", "demo.gif"):
        print(f"wrote {OUT / f}: {(OUT / f).stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    render(*record())
