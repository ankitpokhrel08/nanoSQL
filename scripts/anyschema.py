"""M5: any schema. Qwen2.5-0.5B (+ LoRA) on Spider's unseen databases, graded by execution like every other model.

    python scripts/anyschema.py build                          # download Spider, check gold SQL, token lengths
    python scripts/anyschema.py eval --name base               # base Qwen, zero-shot
    python scripts/anyschema.py eval --name shop_lora --adapter <dir>     # M3.5's shop-trained LoRA

Results: artifacts/runs/anyschema/<name>/eval.json with
    spider_dev     all 1,034 dev questions (20 databases never in Spider train), each with its own schema
    test_human     Ankit's 100 (shop schema), test_simple (22)
Per split: execution accuracy overall and by our level (1-4), plus every prediction.
"""

import argparse
import json
import sqlite3
import time
from collections import Counter, defaultdict

from nanosql.data import spider
from nanosql.data.human_test import load_human, load_simple
from nanosql.data.nl2sql import schema_text as shop_schema_text
from nanosql.evaluation.nl2sql_eval import run_rows, score_predictions
from nanosql.evaluation.sql_validity import classify_level, connect_readonly
from nanosql.paths import DATA_DIR, DB_PATH, RUNS_DIR
from nanosql.pretrained import qwen
from nanosql.training.pretrain import pick_device


def spider_rows(split: str) -> list[dict]:
    rows = spider.load(split)
    for r in rows:
        r["level"] = classify_level(r["sql"])
    return rows


def score_by_db(rows: list[dict], preds: list[str]) -> dict:
    """score_predictions per database (each needs its own connection), then summed."""
    groups = defaultdict(list)
    for r, p in zip(rows, preds):
        groups[r["db_id"]].append((r, p))
    lv, correct, per_db = defaultdict(Counter), [], {}
    for db, items in groups.items():
        m = score_predictions(spider.connect(db), [r for r, _ in items], [p for _, p in items], n_failures=0)
        correct += m["correct_ids"]
        per_db[db] = {"n": m["n"], "exec_acc": m["exec_acc"]}
        for k, v in m["by_level"].items():
            for f in ("exec_acc", "exact_match", "valid"):
                lv[k][f] += v[f] * v["n"]
            lv[k]["n"] += v["n"]
    tot = sum(lv.values(), Counter())
    rate = lambda c, f: c[f] / c["n"] if c["n"] else 0.0
    return {"n": tot["n"], "exec_acc": rate(tot, "exec_acc"), "exact_match": rate(tot, "exact_match"),
            "valid": rate(tot, "valid"), "by_level": {k: {"n": c["n"], "exec_acc": rate(c, "exec_acc")}
                                                     for k, c in sorted(lv.items())},
            "by_db": per_db, "correct_ids": correct}


def build(args):
    spider.download()
    report = {}
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(qwen.DEFAULT_MODEL)
    for split in ("train", "dev"):
        rows = spider_rows(split)
        bad = []
        for r in rows:
            ok, res = run_rows(spider.connect(r["db_id"]), r["sql"])
            if not ok:
                bad.append({"id": r["id"], "db": r["db_id"], "sql": r["sql"], "error": str(res)})
        lens = [len(tok(qwen.prompt_text(spider.schema_text(r["db_id"]), r["question"]) + r["sql"])["input_ids"])
                for r in rows]
        lens.sort()
        report[split] = {"questions": len(rows), "databases": len({r["db_id"] for r in rows}),
                         "gold_fails": len(bad), "gold_fail_examples": bad[:10],
                         "levels": dict(sorted(Counter(r["level"] for r in rows).items())),
                         "tokens": {"p50": lens[len(lens) // 2], "p95": lens[int(0.95 * len(lens))], "max": lens[-1]}}
        print(split, {k: v for k, v in report[split].items() if k != "gold_fail_examples"}, flush=True)
    overlap = {r["db_id"] for r in spider_rows("train")} & {r["db_id"] for r in spider_rows("dev")}
    report["train_dev_shared_databases"] = sorted(overlap)
    report["example_schema"] = {"db": "concert_singer", "plain": spider.schema_text("concert_singer"),
                                "keys": spider.schema_text("concert_singer", keys=True)}
    print(report["example_schema"]["keys"])
    out = DATA_DIR / "spider" / "report.json"
    out.write_text(json.dumps(report, indent=2))
    print(f"wrote {out}; databases shared by train and dev: {len(overlap)}")


def evaluate(args):
    spider.download()
    device = pick_device("auto")
    model, tok = qwen.load(qwen.DEFAULT_MODEL, device)
    if args.adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, args.adapter).to(device).eval()
    out = RUNS_DIR / "anyschema" / args.name
    out.mkdir(parents=True, exist_ok=True)
    shop = shop_schema_text(sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True))
    dev = spider_rows("dev")
    runnable = [r for r in dev if run_rows(spider.connect(r["db_id"]), r["sql"])[0]]  # a few Spider golds fail in SQLite
    print(f"spider dev: {len(runnable)}/{len(dev)} gold queries run", flush=True)
    splits = {"spider_dev": runnable, "test_human": load_human(), "test_simple": load_simple()}
    results = {}
    for name, rows in splits.items():
        if args.splits and name not in args.splits:
            continue
        if args.limit:
            rows = rows[: args.limit]
        t0 = time.time()
        prompts = [qwen.prompt_text(spider.schema_text(r["db_id"], args.keys) if "db_id" in r else shop, r["question"])
                   for r in rows]
        preds = qwen.generate(model, tok, prompts, device, batch_size=args.batch)
        m = score_by_db(rows, preds) if name.startswith("spider") else score_predictions(connect_readonly(), rows, preds)
        m["predictions"] = [{"id": r["id"], "db": r.get("db_id"), "question": r["question"], "gold": r["sql"], "pred": p}
                            for r, p in zip(rows, preds)]
        results[name] = m
        lv = "  ".join(f"L{k} {100 * v['exec_acc']:.0f}%" for k, v in m["by_level"].items())
        print(f"{args.name}: {name:11s} n={m['n']:5d}  exec {100 * m['exec_acc']:5.1f}%  valid {100 * m['valid']:5.1f}%"
              f"  | {lv}  ({time.time() - t0:.0f}s)", flush=True)
    f = out / "eval.json"
    old = json.loads(f.read_text()) if f.exists() else {}
    f.write_text(json.dumps({**old, **results}, indent=2))
    print(f"wrote {f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "eval"])
    ap.add_argument("--name", default="base")
    ap.add_argument("--adapter", default=None, help="LoRA adapter directory (none = the base model)")
    ap.add_argument("--keys", action="store_true", help="add foreign keys to the schema text")
    ap.add_argument("--splits", nargs="+", default=None)
    ap.add_argument("--limit", type=int, default=0, help="first N questions per split (smoke test)")
    ap.add_argument("--batch", type=int, default=16)
    args = ap.parse_args()
    {"build": build, "eval": evaluate}[args.cmd](args)


if __name__ == "__main__":
    main()
