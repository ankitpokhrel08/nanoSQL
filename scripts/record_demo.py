"""Record the app answering questions, with handwritten subtitles -> assets/demo.gif (and artifacts/article/demo.mp4).

    # 1. the app, exactly as the public demo runs it (8-bit GGUF, demo databases)
    NANOSQL_ADAPTER=$PWD/artifacts/hf/nanoSQL-Coder-1.5B-RL-Q8_0.gguf \
        streamlit run deploy/streamlit/streamlit_app.py --server.port 8597 --server.headless true
    # 2. drive it with Playwright, then caption and encode with ffmpeg
    python scripts/record_demo.py

Frames are real screenshots taken while the app works (answers are not sped up). Captions are drawn over the app with
Pillow in the Kalam font used by the article charts (artifacts/article/fonts/).
"""

import io
import shutil
import subprocess
import time

from PIL import Image, ImageDraw, ImageFont

from nanosql.paths import ARTIFACTS, ROOT

URL = "http://localhost:8597"
OUT = ROOT / "assets"  # the GIF, shown in the READMEs
VIDEO = ARTIFACTS / "article" / "demo.mp4"  # for posts, not in git
WORK = ARTIFACTS / "demo_video"
FONT = ARTIFACTS / "article" / "fonts" / "Kalam-Bold.ttf"
W, H, SCALE = 1280, 800, 1.5  # browser viewport, screenshot scale
SIDEBAR = 300  # sidebar width, in viewport pixels
FPS = 12

QUESTIONS = [  # (question, caption from asking to the next question); every answer checked against a hand-written query
    ("how many sales were made with each payment method?", "plain English in, SQL out: it runs and shows the rows"),
    ("how many customers are in each loyalty tier?", "every answer shows the exact SQL that ran, ready to copy"),
    ("list all baristas and their hourly wage, highest paid first", "it finds the right table and columns from the schema"),
    ("show the 5 best selling products and how many units each sold", "a harder one: it joins the tables on its own"),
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


def subtitle(frame: Image.Image, text: str) -> Image.Image:
    """Write the caption over the app like a film subtitle: no box, dark handwriting with a white outline, centred
    under the chat box (the app's own white background)."""
    s = frame.width / W
    d = ImageDraw.Draw(frame)
    font = ImageFont.truetype(str(FONT), int(30 * s))
    x = (SIDEBAR + W) / 2 * s  # centre of the main column, clear of the sidebar
    d.text((x, (H - 30) * s), text, font=font, fill="#14161A", anchor="mm", stroke_width=int(4 * s),
           stroke_fill="#FFFFFF")
    return frame


def intro_frames(width: int, height: int):
    """Title card typed out like a typewriter: "Introducing", "nanoSQL", then the tagline, with a blinking cursor.
    Each line types from where it will finally sit, so nothing shifts as letters appear. Yields PIL images."""
    s = width / 1600
    small = ImageFont.truetype(str(FONT).replace("Bold", "Regular"), int(46 * s))
    big = ImageFont.truetype(str(FONT), int(170 * s))
    measure = ImageDraw.Draw(Image.new("RGB", (1, 1)))
    cx, cy = width / 2, height / 2
    lines = [  # (text, font, y, colour of each character)
        ("Introducing", small, cy - 150 * s, ["#5B6270"] * 11),
        ("nanoSQL", big, cy, ["#14161A"] * 4 + ["#0B6E66"] * 3),
        ("ask your database in plain English", small, cy + 150 * s, ["#5B6270"] * 34),
    ]
    per_frame = [1, 0.5, 2]  # characters typed per frame (0.5: two frames per letter, so the name lands slower)

    def draw(shown: list[int], cursor: bool):
        img = Image.new("RGB", (width, height), "#FFFFFF")
        d = ImageDraw.Draw(img)
        end = None
        for (text, font, y, colours), n in zip(lines, shown):
            x = cx - measure.textlength(text, font=font) / 2
            for ch, col in zip(text[:n], colours):
                d.text((x, y), ch, font=font, fill=col, anchor="lm")
                x += measure.textlength(ch, font=font)
            if n:
                end = (x, y, font.size)
        if cursor and end:
            x, y, size = end
            d.rectangle([x + 4 * s, y - size * 0.42, x + 4 * s + max(3, int(4 * s)), y + size * 0.38], fill="#0B6E66")
        return img

    shown, frame = [0, 0, 0], 0
    for i, (text, _, _, _) in enumerate(lines):
        typed = 0.0
        while shown[i] < len(text):
            typed += per_frame[i]
            shown[i] = min(len(text), int(typed))
            yield draw(shown, True)
            frame += 1
        for k in range(4):  # short pause before the next line
            yield draw(shown, True)
    for k in range(20):  # hold, cursor blinking
        yield draw(shown, (k // 4) % 2 == 0)


def add_intro(video, fade: float = 0.5):
    """Prepend the typed title card to the video, fading into the demo."""
    probe = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                            "stream=width,height", "-of", "csv=p=0", str(video)], capture_output=True, text=True)
    width, height = map(int, probe.stdout.strip().split(","))
    frames = WORK / "intro"
    shutil.rmtree(frames, ignore_errors=True)
    frames.mkdir(parents=True)
    n = 0
    for n, img in enumerate(intro_frames(width, height), 1):
        img.save(frames / f"{n:04d}.png")
    seconds = n / FPS
    plain = video.with_name(video.stem + "_plain.mp4")
    shutil.move(video, plain)
    try:
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(FPS), "-i", str(frames / "%04d.png"),
                        "-i", str(plain), "-filter_complex",
                        f"[0]fps={FPS},format=yuv420p,setsar=1,settb=AVTB[a];"
                        f"[1]fps={FPS},format=yuv420p,setsar=1,settb=AVTB[b];"
                        f"[a][b]xfade=transition=fade:duration={fade}:offset={seconds - fade},fps=30[v]",
                        # LinkedIn-ready: 30 fps constant, sharp text, a silent AAC track, playable while loading
                        "-f", "lavfi", "-i", "anullsrc=channel_layout=stereo:sample_rate=48000",
                        "-map", "[v]", "-map", "2:a", "-shortest",
                        "-c:v", "libx264", "-profile:v", "high", "-pix_fmt", "yuv420p", "-crf", "16",
                        "-c:a", "aac", "-b:a", "128k", "-movflags", "+faststart", str(video)], check=True)
    except subprocess.CalledProcessError:
        shutil.move(plain, video)
        raise
    plain.unlink()


def render(frames, captions):
    shutil.rmtree(WORK, ignore_errors=True)
    WORK.mkdir(parents=True)
    n = int(frames[-1][0] * FPS) + 1
    fi = ci = 0
    for i in range(n):
        t = i / FPS
        while fi + 1 < len(frames) and frames[fi + 1][0] <= t:
            fi += 1
        while ci + 1 < len(captions) and captions[ci + 1][0] <= t:
            ci += 1
        shot = Image.open(io.BytesIO(frames[fi][1])).convert("RGB")
        subtitle(shot, captions[ci][1]).save(WORK / f"{i:05d}.png")
    OUT.mkdir(exist_ok=True)
    seq = ["-framerate", str(FPS), "-i", str(WORK / "%05d.png")]
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", *seq, "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "22",
                    "-vf", "scale=1600:-2", str(VIDEO)], check=True)
    gif_vf = "fps=8,scale=960:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=128[p];[b][p]paletteuse=dither=bayer"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", *seq, "-vf", gif_vf, str(OUT / "demo.gif")], check=True)
    add_intro(VIDEO)  # the video gets a title card; the README GIF starts straight in the app
    for f in (VIDEO, OUT / "demo.gif"):
        print(f"wrote {f}: {f.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    render(*record())
