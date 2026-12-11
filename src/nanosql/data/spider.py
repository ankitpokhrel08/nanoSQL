"""Spider (Yu et al. 2018, CC BY-SA 4.0): text-to-SQL over 166 small SQLite databases (M5: any schema).

    download()                        # -> artifacts/data/spider/ (206 MB zip from HF HAL-9001/spider-databases)
    rows = load("dev")                # [{id, db_id, question, sql}, ...]; "train" = train_spider + train_others
    schema_text(db_id)                # "singer(singer_id, name, country, ...)" one line per table, read from the DB
    con = connect(db_id)              # read-only connection, for running gold and predicted SQL

Train and dev use different databases, so dev measures what we want: SQL for a schema never seen in training.
The schema is read from the SQLite file itself (PRAGMA table_info), the same way M3's shop schema is, so the prompt
format matches what the model already knows.
"""

import json
import sqlite3
import zipfile
from functools import lru_cache
from pathlib import Path

from nanosql.paths import DATA_DIR

DIR = DATA_DIR / "spider"
REPO, ZIP = "HAL-9001/spider-databases", "spider_data.zip"


def root() -> Path:
    """The folder holding dev.json and database/ (the zip may add a top-level folder)."""
    for p in [DIR, *DIR.glob("*")]:
        if (p / "dev.json").exists():
            return p
    raise FileNotFoundError(f"Spider not found in {DIR}: run download()")


def download() -> Path:
    try:
        return root()
    except FileNotFoundError:
        pass
    from huggingface_hub import hf_hub_download

    z = hf_hub_download(REPO, ZIP, repo_type="dataset", local_dir=DIR / "raw")
    with zipfile.ZipFile(z) as f:
        f.extractall(DIR)
    Path(z).unlink()
    return root()


def db_path(db_id: str) -> Path:
    r = root()
    for d in ("database", "test_database"):
        p = r / d / db_id / f"{db_id}.sqlite"
        if p.exists():
            return p
    raise FileNotFoundError(db_id)


def connect(db_id: str) -> sqlite3.Connection:
    con = sqlite3.connect(f"file:{db_path(db_id)}?mode=ro", uri=True)
    con.text_factory = lambda b: b.decode("utf-8", errors="replace")  # a few Spider DBs hold latin-1 bytes
    return con


@lru_cache(maxsize=None)
def schema_text(db_id: str, keys: bool = False) -> str:
    """One line per table: name(col, col, ...). keys=True appends the foreign keys: "-- concert.stadium_id = stadium.stadium_id"."""
    con = connect(db_id)
    tables = [r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'")]
    lines = []
    for t in tables:
        cols = [r[1] for r in con.execute('PRAGMA table_info("%s")' % t)]
        lines.append(f"{t}({', '.join(cols)})")
    if keys:
        for t in tables:
            for r in con.execute('PRAGMA foreign_key_list("%s")' % t):
                lines.append(f"-- {t}.{r[3]} = {r[2]}.{r[4]}")
    return "\n".join(lines)


def load(split: str) -> list[dict]:
    files = {"train": ["train_spider.json", "train_others.json"], "dev": ["dev.json"]}[split]
    rows = []
    for f in files:
        for ex in json.loads((root() / f).read_text()):
            rows.append({"id": f"{split}{len(rows)}", "db_id": ex["db_id"], "question": ex["question"],
                         "sql": ex["query"].strip().rstrip(";")})
    return rows
