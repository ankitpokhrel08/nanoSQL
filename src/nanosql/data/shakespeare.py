"""Tiny Shakespeare (~1 MB): optional smoke-test dataset for the training loop."""

import urllib.request
from pathlib import Path

from nanosql.paths import RAW_DIR

URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"


def download(out_dir: Path = RAW_DIR / "shakespeare") -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    text = urllib.request.urlopen(URL).read().decode("utf-8")
    split = int(len(text) * 0.9)
    (out_dir / "train.txt").write_text(text[:split])
    (out_dir / "val.txt").write_text(text[split:])
    return out_dir
