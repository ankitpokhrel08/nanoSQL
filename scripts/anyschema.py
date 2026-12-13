"""M5: any schema. Qwen2.5-0.5B (+ LoRA) on Spider's unseen databases, graded by execution like every other model.

    python scripts/anyschema.py build                          # download Spider, check gold SQL, token lengths
    python scripts/anyschema.py eval --name base               # base Qwen, zero-shot
    python scripts/anyschema.py eval --name shop_lora --adapter <dir>     # M3.5's shop-trained LoRA
    python scripts/anyschema.py train --arm A --keys           # LoRA on Spider train, then eval (B: + shop pairs)
    python scripts/anyschema.py eval --name spider_B --adapter <dir> --keys --vote 8      # + execution voting
    python scripts/anyschema.py eval --name coder15_test --adapter <dir> --keys --splits spider_test   # official test set
    python scripts/anyschema.py train --arm B --keys --model Qwen/Qwen2.5-Coder-1.5B --grad-ckpt --name coder15_B
    python scripts/anyschema.py train --arm B --keys --values --name spider_B_values   # + example column values
    python scripts/anyschema.py rl --keys --model Qwen/Qwen2.5-Coder-1.5B --adapter <SFT dir> --name coder15_rl  # GRPO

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

from nanosql.app.db import schema_of
from nanosql.data import spider
from nanosql.data.human_test import load_human, load_simple
from nanosql.data.nl2sql import schema_text as shop_schema_text
from nanosql.evaluation.nl2sql_eval import run_rows, score_predictions, vote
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


def evaluate(args, model=None, tok=None):
    spider.download()
    device = pick_device("auto")
    gen = None
    if args.gguf:  # the 8-bit merged model the public demo runs (llama.cpp): greedy only
        from nanosql.app.engine import GgufEngine

        eng = GgufEngine(args.gguf)
        gen = lambda prompts: [eng.greedy(p) for p in prompts]  # noqa: E731
        args.vote = 0
    elif model is None:
        model, tok = qwen.load(args.model, device)
    if gen is None and args.adapter and not hasattr(model, "peft_config"):
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, args.adapter).to(device).eval()
    out = RUNS_DIR / "anyschema" / args.name
    out.mkdir(parents=True, exist_ok=True)
    shop = shop_prompt_schema(args)
    dev = spider_rows("dev")
    runnable = [r for r in dev if run_rows(spider.connect(r["db_id"]), r["sql"])[0]]  # a few Spider golds fail in SQLite
    print(f"spider dev: {len(runnable)}/{len(dev)} gold queries run", flush=True)
    splits = {"spider_dev": runnable, "test_human": load_human(), "test_simple": load_simple()}
    if args.splits and "spider_test" in args.splits:  # the official test set: only on request, never used to choose
        test = spider_rows("test")
        splits["spider_test"] = [r for r in test if run_rows(spider.connect(r["db_id"]), r["sql"])[0]]
        print(f"spider test: {len(splits['spider_test'])}/{len(test)} gold queries run", flush=True)
    results = {}
    for name, rows in splits.items():
        if args.splits and name not in args.splits:
            continue
        if args.limit:
            rows = rows[: args.limit]
        t0 = time.time()
        prompts = [qwen.prompt_text(spider.schema_text(r["db_id"], args.keys, args.values) if "db_id" in r else shop, r["question"])
                   for r in rows]
        preds = gen(prompts) if gen else qwen.generate(model, tok, prompts, device, batch_size=args.batch,
                                                       max_new=256 if args.multiline else 128, multiline=args.multiline)
        score = (lambda ps: score_by_db(rows, ps)) if name.startswith("spider") else \
            (lambda ps: score_predictions(connect_readonly(), rows, ps))
        m = score(preds)
        m["predictions"] = [{"id": r["id"], "db": r.get("db_id"), "question": r["question"], "gold": r["sql"], "pred": p}
                            for r, p in zip(rows, preds)]
        report(args.name, name, m, t0)
        if args.vote:
            # greedy + N samples per question; the database picks the answer most candidates agree on
            t0 = time.time()
            samples = qwen.sample(model, tok, prompts, device, n=args.vote, batch_size=max(1, args.batch // 4))
            cons = [spider.connect(r["db_id"]) if "db_id" in r else connect_readonly() for r in rows]
            cands = [[p, *s] for p, s in zip(preds, samples)]
            voted = [vote(c, cs) for c, cs in zip(cons, cands)]
            m["vote"] = {k: v for k, v in score(voted).items() if k not in ("failures", "by_db")}
            # oracle: some candidate is right (upper bound for any way of choosing among them)
            any_ok = set()
            for k in range(len(cands[0])):
                any_ok |= set(score([c[k] for c in cands])["correct_ids"])
            m["vote"]["oracle_exec_acc"] = len(any_ok) / len(rows)
            for p, v, cs in zip(m["predictions"], voted, cands):
                p["voted"], p["candidates"] = v, cs
            report(args.name, name + "+vote", m["vote"], t0)
            print(f"   oracle (any of {len(cands[0])} candidates right): {100 * m['vote']['oracle_exec_acc']:.1f}%",
                  flush=True)
        results[name] = m
    f = out / "eval.json"
    old = json.loads(f.read_text()) if f.exists() else {}
    f.write_text(json.dumps({**old, **results}, indent=2))
    print(f"wrote {f}")


def shop_prompt_schema(args) -> str:
    """Shop prompt schema. M5 arms: the plain M3 text (no keys). --values arms: keys + values like any other database,
    so shop rows look exactly like what the app shows the model for shop.db."""
    con = sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True)
    return schema_of(con, args.keys, True) if args.values else shop_schema_text(con)


def report(run: str, split: str, m: dict, t0: float):
    lv = "  ".join(f"L{k} {100 * v['exec_acc']:.0f}%" for k, v in m["by_level"].items())
    print(f"{run}: {split:16s} n={m['n']:5d}  exec {100 * m['exec_acc']:5.1f}%  valid {100 * m['valid']:5.1f}%"
          f"  | {lv}  ({time.time() - t0:.0f}s)", flush=True)


def train(args):
    """Arm A: Spider train. Arm B: Spider train + an equal-sized random sample of the M3 shop pairs.
    ~args.epochs passes over the arm's data (M3's 2000 x 128 would be ~30 passes over Spider: memorising)."""
    import math
    import random

    spider.download()
    device = pick_device("auto")
    rows = [r for r in spider_rows("train") if run_rows(spider.connect(r["db_id"]), r["sql"])[0]]
    for r in rows:
        r["schema"] = spider.schema_text(r["db_id"], args.keys, args.values)
    if args.arm == "B":
        shop = [json.loads(l) for l in (DATA_DIR / "nl2sql" / "train.jsonl").read_text().splitlines()]
        rows += random.Random(0).sample(shop, len(rows))  # shop rows use the shared shop schema
    steps = math.ceil(args.epochs * len(rows) / args.batch_examples)
    out = RUNS_DIR / "anyschema" / args.name
    out.mkdir(parents=True, exist_ok=True)
    print(f"arm {args.arm}: {len(rows)} examples, {steps} steps x {args.batch_examples} (~{args.epochs} passes)",
          flush=True)
    model, tok = qwen.load(args.model, device)
    shop_schema = shop_prompt_schema(args)
    # memory: Qwen scores all 152k vocabulary entries at every position (in fp32 for the loss), so a micro-batch of
    # 4 x 1150 tokens needs ~3 GB just for that and ran out of memory on a T4. Drop the few very long examples.
    n0 = len(rows)
    rows = [r for r in rows if len(tok(qwen.prompt_text(r.get("schema", shop_schema), r["question"]) + r["sql"])
                                   ["input_ids"]) <= args.max_tokens]
    print(f"dropped {n0 - len(rows)} of {n0} examples longer than {args.max_tokens} tokens", flush=True)
    model = qwen.train_lora(model, tok, shop_schema, rows, device, steps, args.batch_examples, args.micro,
                            warmup=max(10, steps // 20), grad_ckpt=args.grad_ckpt,
                            max_hours=args.max_hours)
    model.save_pretrained(out / "adapter")
    # the prompt format this adapter was trained with: the app / notebook read it and build the same schema text
    (out / "adapter" / "prompt.json").write_text(json.dumps({"base": args.model, "keys": args.keys,
                                                             "values": args.values}))
    args.adapter = str(out / "adapter")
    evaluate(args, model=model, tok=tok)


def rl(args):
    """M7: GRPO from an SFT adapter on Spider train questions, reward = execution match (src/nanosql/pretrained/grpo.py).
    Questions whose gold result is empty are dropped: any query returning nothing would score 1."""
    from peft import PeftModel

    from nanosql.evaluation.nl2sql_eval import same_result
    from nanosql.pretrained.grpo import train_grpo

    spider.download()
    device = pick_device("auto")
    model, tok = qwen.load(args.model, device)
    if args.grad_ckpt:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
    model = PeftModel.from_pretrained(model, args.adapter, is_trainable=True)
    if args.beta > 0:
        model.load_adapter(args.adapter, adapter_name="ref")  # frozen copy: the KL reference
        model.set_adapter("default")
    cons = {}
    con = lambda db: cons.setdefault(db, spider.connect(db))
    rows = []
    for r in spider_rows("train"):
        ok, res = run_rows(con(r["db_id"]), r["sql"])
        if ok and res:
            r["prompt"] = qwen.prompt_text(spider.schema_text(r["db_id"], args.keys, args.values), r["question"])
            if len(tok(r["prompt"] + r["sql"])["input_ids"]) <= args.max_tokens:
                rows.append(r)
    print(f"rl: {len(rows)} Spider train questions (gold runs, non-empty, <= {args.max_tokens} tokens)", flush=True)
    out = RUNS_DIR / "anyschema" / args.name
    out.mkdir(parents=True, exist_ok=True)

    def save(m):
        m.save_pretrained(out / "adapter", selected_adapters=["default"])
        (out / "adapter" / "prompt.json").write_text(json.dumps({"base": args.model, "keys": args.keys,
                                                                 "values": args.values}))

    reward = lambda r, sql: float(same_result(con(r["db_id"]), sql, r["sql"])[1])
    model, hist = train_grpo(model, tok, rows, reward, device, args.rl_steps, questions=args.questions,
                             group=args.group, micro=args.micro, lr=args.rl_lr, beta=args.beta,
                             max_hours=args.max_hours, save_fn=save)
    save(model)
    (out / "rl_history.json").write_text(json.dumps(hist))
    model.set_adapter("default")
    args.adapter = str(out / "adapter")
    evaluate(args, model=model, tok=tok)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "eval", "train", "rl"])
    ap.add_argument("--arm", choices=["A", "B"], default="A")
    ap.add_argument("--epochs", type=float, default=3)
    ap.add_argument("--batch-examples", type=int, default=128)
    ap.add_argument("--micro", type=int, default=16)
    ap.add_argument("--max-tokens", type=int, default=600, help="train: skip longer examples (GPU memory)")
    ap.add_argument("--name", default="base")
    ap.add_argument("--model", default=qwen.DEFAULT_MODEL, help="HF base model, e.g. Qwen/Qwen2.5-Coder-1.5B")
    ap.add_argument("--grad-ckpt", action="store_true", help="train: gradient checkpointing (bigger models)")
    ap.add_argument("--max-hours", type=float, default=0, help="train: cut steps to fit this time budget")
    ap.add_argument("--vote", type=int, default=0, help="eval: also sample N answers per question, vote by result")
    ap.add_argument("--adapter", default=None, help="LoRA adapter directory (none = the base model)")
    ap.add_argument("--multiline", action="store_true",
                    help="eval: read SQL written over several lines (untrained base models), see prompt.first_statement")
    ap.add_argument("--gguf", default=None, help="eval: a merged GGUF model run by llama.cpp instead of --model/--adapter")
    ap.add_argument("--keys", action="store_true", help="add foreign keys to the schema text")
    ap.add_argument("--values", action="store_true", help="add example values of categorical columns (M6)")
    ap.add_argument("--splits", nargs="+", default=None)
    ap.add_argument("--limit", type=int, default=0, help="first N questions per split (smoke test)")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--rl-steps", type=int, default=300, help="rl: GRPO steps")
    ap.add_argument("--questions", type=int, default=16, help="rl: questions per step")
    ap.add_argument("--group", type=int, default=8, help="rl: sampled answers per question")
    ap.add_argument("--rl-lr", type=float, default=2e-5)
    ap.add_argument("--beta", type=float, default=0.04, help="rl: KL weight to the starting adapter (0 = off)")
    args = ap.parse_args()
    {"build": build, "eval": evaluate, "train": train, "rl": rl}[args.cmd](args)


if __name__ == "__main__":
    main()
