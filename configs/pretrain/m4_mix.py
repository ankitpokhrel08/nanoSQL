"""M4 P2: as P1 (m4_english.py), but 85% English, 10% SQL text, 5% question -> SQL (Gretel, other schemas).
At 600M tokens the SQL text (18.6M tokens) is read ~3.2 times and Gretel question -> SQL (5.7M) ~5.3 times."""

import runpy as _runpy
from pathlib import Path as _Path

globals().update({k: v for k, v in _runpy.run_path(str(_Path(__file__).with_name("m4_english.py"))).items()
                  if not k.startswith("_")})
train_mix = {"fineweb_000.bin+fineweb_001.bin": 0.85, "sql_corpus.bin+gretel_sql.bin": 0.10, "gretel_qa.bin": 0.05}
