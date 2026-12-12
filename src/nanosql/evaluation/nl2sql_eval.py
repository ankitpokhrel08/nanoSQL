"""Question -> SQL evaluation (M3). The database is the referee: a prediction is right when it returns the gold rows.

    pred = generate_sql(model, tok, device, schema, questions)        # greedy, stops at <|endoftext|>
    m = evaluate_split(model, tok, device, con, rows)                  # rows: [{question, sql, level}, ...]

Metrics (all per difficulty level too):
    execution accuracy  pred and gold return the same rows (main metric)
    exact match         same SQL after normalising whitespace and case (outside string literals)
    valid SQL           pred runs without error

Comparing rows: as a multiset (order ignored), unless the gold SQL has ORDER BY; then order matters. A tie in the
sort key (two staff on the same salary) can make two correct queries list the tied rows differently, so an
ordered mismatch still counts as correct if the rows match as a multiset and the prediction sorts by the gold
query's sort expression first (it may add a tie-breaker such as ", name").
"""

import re
import sqlite3
from collections import Counter, defaultdict

import torch

from nanosql.data.nl2sql import format_prompt, normalise_sql
from nanosql.evaluation.sql_validity import execute

ORDER_BY = re.compile(r"\bORDER\s+BY\s+(.+?)(?:\s+LIMIT\b|$)", re.I | re.S)


def run_rows(con, sql: str, timeout_s: float = 2.0, max_rows: int = 5000):
    """-> (ok, rows or error). Floats rounded so 69219.17808 == 69219.178080000001."""
    ok, _, err = execute(con, sql, timeout_s)
    if not ok:
        return False, err
    rows = con.execute(sql).fetchmany(max_rows)
    return True, [tuple(round(v, 4) if isinstance(v, float) else v for v in r) for r in rows]


def vote(con, cands: list[str], run=None) -> str:
    """Execution voting: run every candidate, drop the ones that error, and return one from the largest group that
    returns the same rows (M6). Ties go to the earliest candidate (cands[0] is the greedy answer). None run: greedy."""
    run = run or run_rows  # run(con, sql) -> (ok, rows); the app passes its locked-down runner
    groups = {}
    for c in cands:
        ok, res = run(con, c)
        if ok:
            key = tuple(sorted(map(repr, res)))
            groups.setdefault(key, []).append(c)
    if not groups:
        return cands[0]
    best = max(groups.values(), key=len)  # max keeps the first of equal-sized groups: insertion order = earliest
    return best[0]


def order_key(sql: str) -> str | None:
    """The outer query's sort expression: the last ORDER BY (an earlier one may sit inside a subquery)."""
    i = sql.upper().rfind("ORDER BY")
    m = ORDER_BY.search(sql, i) if i >= 0 else None
    return normalise_sql(m.group(1)) if m else None


def same_result(con, pred: str, gold: str) -> tuple[bool, bool]:
    """-> (pred is valid SQL, pred returns the gold result)."""
    ok_p, rp = run_rows(con, pred)
    if not ok_p:
        return False, False
    ok_g, rg = run_rows(con, gold)
    assert ok_g, f"gold SQL fails: {gold} ({rg})"
    if Counter(rp) != Counter(rg):
        return True, False
    if order_key(gold) is None or rp == rg:
        return True, True
    # same rows, different order: correct only if pred sorts by gold's key first (it may add a tie-breaker)
    pk, gk = order_key(pred), order_key(gold)
    return True, pk is not None and (pk == gk or pk.startswith(gk + ","))


@torch.no_grad()
def generate_sql(model, tok, device, schema: str, questions: list[str], max_new: int = 128,
                 batch_size: int = 64) -> list[str]:
    """Greedy decoding. Prompts of equal token length are batched together (no padding needed)."""
    prompts = [[tok.eot_id] + tok.encode(format_prompt(schema, q)) for q in questions]
    out = [None] * len(prompts)
    by_len = defaultdict(list)
    for i, p in enumerate(prompts):
        by_len[len(p)].append(i)
    model.eval()
    for length, idxs in by_len.items():
        for b in range(0, len(idxs), batch_size):
            chunk = idxs[b : b + batch_size]
            x = torch.tensor([prompts[i] for i in chunk], dtype=torch.long, device=device)
            new = min(max_new, model.cfg.block_size - length)
            gen = model.generate(x, new, temperature=0, stop_token=tok.eot_id)[:, length:].tolist()
            for i, row in zip(chunk, gen):
                if tok.eot_id in row:
                    row = row[: row.index(tok.eot_id)]
                out[i] = tok.decode(row).strip()
    return out


def evaluate_split(model, tok, device, con, rows: list[dict], schema: str, n_failures: int = 20) -> dict:
    preds = generate_sql(model, tok, device, schema, [r["question"] for r in rows])
    return score_predictions(con, rows, preds, n_failures)


def score_predictions(con, rows: list[dict], preds: list[str], n_failures: int = 20) -> dict:
    """Grade predicted SQL against gold rows. Shared by every model (ours, Qwen), so all numbers are comparable."""
    per_level = defaultdict(lambda: Counter())
    failures, correct_ids = [], []
    for r, pred in zip(rows, preds):
        golds = r.get("alts") or [r["sql"]]  # hand-written questions may accept several column lists
        checks = [same_result(con, pred, g) for g in golds]
        valid, correct = checks[0][0], any(c for _, c in checks)
        exact = any(normalise_sql(pred) == normalise_sql(g) for g in golds)
        c = per_level[r.get("level", 0)]
        c["n"] += 1
        c["exec"] += correct
        c["exact"] += exact
        c["valid"] += valid
        if not correct and len(failures) < n_failures:
            failures.append({"question": r["question"], "gold": r["sql"], "pred": pred, "valid": valid,
                             "level": r.get("level"), "template": r.get("template")})
        if correct and "id" in r:
            correct_ids.append(r["id"])
    tot = sum(per_level.values(), Counter())
    rate = lambda c, k: c[k] / c["n"] if c["n"] else 0.0
    return {"n": tot["n"], "exec_acc": rate(tot, "exec"), "exact_match": rate(tot, "exact"), "valid": rate(tot, "valid"),
            "by_level": {lvl: {"n": c["n"], "exec_acc": rate(c, "exec"), "exact_match": rate(c, "exact"),
                               "valid": rate(c, "valid")} for lvl, c in sorted(per_level.items())},
            "failures": failures, "correct_ids": correct_ids}
