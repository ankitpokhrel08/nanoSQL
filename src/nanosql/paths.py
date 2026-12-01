"""Every generated file lives under ARTIFACTS (gitignored, fully reproducible from scripts/).

    artifacts/
    ├── data/shop.db                 toy SQLite database
    ├── data/sql_corpus/             synthetic SQL train/val (+ tokenized .bin caches)
    ├── data/raw/                    downloaded datasets
    ├── tokenizers/                  trained BPE tokenizers + reports
    └── runs/<run_name>/             config, log.jsonl, checkpoints, samples, eval

Override with NANOSQL_ARTIFACTS (Kaggle sets it to /kaggle/working/artifacts).
"""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ARTIFACTS = Path(os.environ.get("NANOSQL_ARTIFACTS", ROOT / "artifacts"))

DATA_DIR = ARTIFACTS / "data"
DB_PATH = DATA_DIR / "shop.db"
CORPUS_DIR = DATA_DIR / "sql_corpus"
RAW_DIR = DATA_DIR / "raw"
TOKENIZER_DIR = ARTIFACTS / "tokenizers"
RUNS_DIR = ARTIFACTS / "runs"


def artifact(path: str | Path) -> Path:
    """Resolve a config path: absolute paths stay, relative ones are under ARTIFACTS."""
    p = Path(path)
    return p if p.is_absolute() else ARTIFACTS / p
