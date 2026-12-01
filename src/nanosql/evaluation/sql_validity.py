"""Unconditional SQL generation eval: is the generated SQL valid, varied, and new?

CLI: scripts/evaluate.py

Metrics (Phase1.md §8):
    valid_rate      % of samples that execute on shop.db without error   <- the headline number
    nonempty_rate   % of valid samples that return >= 1 row
    levels          share of samples per difficulty level (1-4)
    unique_rate     % of samples that are distinct
    memorized_rate  % of samples that appear verbatim in train.txt (copying, not generalising)
"""

import re
import sqlite3
import time
from collections import Counter
from pathlib import Path

from nanosql.paths import CORPUS_DIR, DB_PATH

TRAIN_PATH = CORPUS_DIR / "train.txt"


# ---------------------------------------------------------------------------
# safe execution
# ---------------------------------------------------------------------------
def connect_readonly(db_path=DB_PATH) -> sqlite3.Connection:
    """Model output is untrusted: open read-only so DROP/DELETE/INSERT can't touch the DB."""
    return sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, check_same_thread=False)


def execute(con: sqlite3.Connection, sql: str, timeout_s: float = 2.0, max_rows: int = 10_000):
    """Run one statement. Returns (ok, n_rows, error). A query that runs longer than
    timeout_s (e.g. an accidental 4-way cross join) is aborted and counts as invalid."""
    deadline = time.monotonic() + timeout_s
    con.set_progress_handler(lambda: int(time.monotonic() > deadline), 10_000)
    try:
        rows = con.execute(sql).fetchmany(max_rows)
        return True, len(rows), None
    except (sqlite3.Error, sqlite3.Warning, ValueError) as e:  # Warning: "You can only execute one statement"
        return False, 0, f"{type(e).__name__}: {e}"
    finally:
        con.set_progress_handler(None, 0)


# ---------------------------------------------------------------------------
# level classification (same ladder as the generator)
# ---------------------------------------------------------------------------
_AGG = re.compile(r"\b(COUNT|SUM|AVG|MIN|MAX)\s*\(", re.I)


def classify_level(sql: str) -> int:
    s = sql.upper()
    n_joins = len(re.findall(r"\bJOIN\b", s))
    if n_joins >= 2 or "(SELECT" in s.replace(" ", "") or "EXISTS" in s:
        return 4
    if n_joins == 1:
        return 3
    if "GROUP BY" in s or _AGG.search(s):
        return 2
    return 1


# ---------------------------------------------------------------------------
# metrics
# ---------------------------------------------------------------------------
def load_train_set(path=TRAIN_PATH) -> set[str]:
    path = Path(path)
    return set(path.read_text().splitlines()) if path.exists() else set()


def evaluate(samples: list[str], con: sqlite3.Connection, train_set: set[str] | None = None) -> dict:
    samples = [s.strip() for s in samples]
    n = len(samples)
    results = [execute(con, s) if s else (False, 0, "empty") for s in samples]
    valid = [s for s, (ok, _, _) in zip(samples, results) if ok]
    nonempty = sum(1 for ok, rows, _ in results if ok and rows > 0)
    errors = Counter(err.split(":")[0] + ":" + err.split(":")[1][:40] for ok, _, err in results if not ok and err and ":" in err)
    levels = Counter(classify_level(s) for s in valid)
    invalid = Counter(classify_level(s) for s, (ok, _, _) in zip(samples, results) if not ok)
    out = {
        "n": n,
        "valid_rate": len(valid) / n if n else 0.0,
        "nonempty_rate": nonempty / len(valid) if valid else 0.0,
        "unique_rate": len(set(samples)) / n if n else 0.0,
        "levels": {lvl: levels.get(lvl, 0) / max(len(valid), 1) for lvl in (1, 2, 3, 4)},
        # error rate *within* each level: invalid L4 samples / all L4 samples (level read from the text)
        "invalid_levels": {lvl: invalid.get(lvl, 0) / max(levels.get(lvl, 0) + invalid.get(lvl, 0), 1)
                           for lvl in (1, 2, 3, 4)},
        "level_counts": {lvl: levels.get(lvl, 0) + invalid.get(lvl, 0) for lvl in (1, 2, 3, 4)},
        "top_errors": errors.most_common(5),
    }
    if train_set is not None:
        out["memorized_rate"] = sum(s in train_set for s in samples) / n if n else 0.0
        out["novel_valid_rate"] = sum(s not in train_set for s in valid) / n if n else 0.0
    return out


def format_report(m: dict) -> str:
    lines = [
        f"samples          {m['n']}",
        f"valid SQL        {100 * m['valid_rate']:.1f}%   (target >= 90%)",
        f"non-empty        {100 * m['nonempty_rate']:.1f}% of valid",
        f"unique           {100 * m['unique_rate']:.1f}%",
    ]
    if "memorized_rate" in m:
        lines += [
            f"memorized        {100 * m['memorized_rate']:.1f}%   (verbatim in train.txt)",
            f"novel + valid    {100 * m['novel_valid_rate']:.1f}%",
        ]
    lines.append("levels (valid)   " + "  ".join(f"L{k}: {100 * v:.0f}%" for k, v in m["levels"].items()))
    lines.append("invalid by level " + "  ".join(
        f"L{k}: {100 * v:.1f}% of {m['level_counts'][k]}" for k, v in m["invalid_levels"].items()))
    if m["top_errors"]:
        lines.append("top errors:")
        lines += [f"  {c:4d}  {e}" for e, c in m["top_errors"]]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# sampling from a model
# ---------------------------------------------------------------------------
def sample_queries(model, tok, n: int, device, max_new_tokens: int = 128, temperature: float = 1.0,
                   top_k: int | None = 50, batch_size: int = 50) -> list[str]:
    """Start every sample from <|endoftext|>, generate until the next <|endoftext|>."""
    import torch

    model.eval()
    out = []
    eot = tok.eot_id
    while len(out) < n:
        b = min(batch_size, n - len(out))
        idx = torch.full((b, 1), eot, dtype=torch.long, device=device)
        gen = model.generate(idx, max_new_tokens=max_new_tokens, temperature=temperature, top_k=top_k, stop_token=eot)
        for row in gen[:, 1:].tolist():
            if eot in row:
                row = row[: row.index(eot)]
            # a model trained on multi-query documents may continue past the first query: keep the first one
            out.append(tok.decode(row).strip().split("\n")[0].strip())
    return out



# ---------------------------------------------------------------------------
# held-out completion: finish the first half of val queries (unseen skeletons)
# ---------------------------------------------------------------------------
def heldout_completion(model, tok, device, val_queries: list[str], con, prefix_frac: float = 0.5,
                       temperature: float = 1.0, top_k: int | None = 50, batch_size: int = 50) -> dict:
    """Give the model the first `prefix_frac` of each val query's tokens and let it write the rest.
    Val queries have shapes never seen in training, so this tests generalisation, not recall.
    Reports validity and exact-match per difficulty level."""
    import torch

    model.eval()
    per_level = {lvl: {"n": 0, "valid": 0, "exact": 0} for lvl in (1, 2, 3, 4)}
    examples = []
    for b in range(0, len(val_queries), batch_size):
        batch = val_queries[b : b + batch_size]
        encoded = [tok.encode(q) for q in batch]
        for q, ids in zip(batch, encoded):
            k = max(1, int(len(ids) * prefix_frac))
            prompt = [tok.eot_id] + ids[:k]
            idx = torch.tensor([prompt], dtype=torch.long, device=device)
            out = model.generate(idx, max_new_tokens=model.cfg.block_size - len(prompt), temperature=temperature,
                                 top_k=top_k, stop_token=tok.eot_id)[0, 1:].tolist()
            if tok.eot_id in out:
                out = out[: out.index(tok.eot_id)]
            pred = tok.decode(out).strip()
            ok = execute(con, pred)[0]
            lvl = classify_level(q)
            per_level[lvl]["n"] += 1
            per_level[lvl]["valid"] += ok
            per_level[lvl]["exact"] += pred == q
            if len(examples) < 20:
                examples.append({"prefix": tok.decode(ids[:k]), "gold": q, "pred": pred, "valid": ok})
    n = sum(v["n"] for v in per_level.values())
    return {
        "n": n,
        "valid_rate": sum(v["valid"] for v in per_level.values()) / n,
        "exact_rate": sum(v["exact"] for v in per_level.values()) / n,
        "per_level": {k: {"n": v["n"], "valid_rate": v["valid"] / max(v["n"], 1),
                          "exact_rate": v["exact"] / max(v["n"], 1)} for k, v in per_level.items()},
        "examples": examples,
    }
