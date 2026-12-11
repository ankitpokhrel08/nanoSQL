"""Track B control (M3.5): Qwen2.5-0.5B on the M3 question -> SQL task, graded exactly like our models.

    python scripts/trackb.py fewshot                    # 3 M3 examples in the prompt, no training
    python scripts/trackb.py lora                       # LoRA on the M3 training pairs, then evaluate
    python scripts/trackb.py lora --smoke               # tiny local check
    python scripts/trackb.py lora --eval-only --splits test_human     # re-score a trained adapter (merges results)

Results: artifacts/runs/trackb/<mode>/eval/nl2sql.json (same format as scripts/eval_nl2sql.py), LoRA adapter in
artifacts/runs/trackb/lora/adapter/. Splits: the same fixed samples of val / test_phrasing / test_template as the
M3 eval (--n, seed 0), plus test_human (176) and test_simple (22).
"""

import argparse
import json
import random
import sqlite3
import time

import torch

from nanosql.data.human_test import load_human, load_simple
from nanosql.data.nl2sql import schema_text
from nanosql.evaluation.nl2sql_eval import score_predictions
from nanosql.evaluation.sql_validity import connect_readonly
from nanosql.paths import DATA_DIR, DB_PATH, RUNS_DIR
from nanosql.pretrained import qwen
from nanosql.training.pretrain import pick_device

SPLITS = ["val", "test_phrasing", "test_template"]


def split_rows(n: int, seed: int = 0) -> dict:
    out = {}
    for s in SPLITS:
        rows = [json.loads(l) for l in (DATA_DIR / "nl2sql" / f"{s}.jsonl").read_text().splitlines()]
        out[s] = random.Random(seed).sample(rows, min(n, len(rows)))  # identical sample to eval_nl2sql.py
    out["test_human"], out["test_simple"] = load_human(), load_simple()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["fewshot", "lora"])
    ap.add_argument("--model", default=qwen.DEFAULT_MODEL)
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--steps", type=int, default=2000, help="M3 recipe: 2000 steps x 128 examples")
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--micro", type=int, default=16, help="examples per forward pass (gradient accumulation)")
    ap.add_argument("--shots", type=int, default=3)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--eval-only", action="store_true", help="lora: load the saved adapter (trackb/[<model>/]lora/adapter), no training")
    ap.add_argument("--splits", nargs="+", default=None, help="subset of splits to score (results are merged)")
    args = ap.parse_args()
    if args.smoke:
        args.n, args.steps, args.batch, args.micro = 8, 3, 4, 2

    device = pick_device("auto")
    schema = schema_text(sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True))
    train = [json.loads(l) for l in (DATA_DIR / "nl2sql" / "train.jsonl").read_text().splitlines()]
    model, tok = qwen.load(args.model, device)
    # Qwen (M3.5) keeps its original place; other models get their own folder: trackb/smollm2-135m/lora
    slug = args.model.split("/")[-1].lower()
    out_dir = RUNS_DIR / "trackb" / (args.mode if args.model == qwen.DEFAULT_MODEL else f"{slug}/{args.mode}")
    (out_dir / "eval").mkdir(parents=True, exist_ok=True)
    log_f = open(out_dir / ("log.txt" if not args.eval_only else "log_eval.txt"), "w")

    def log(msg):
        print(msg, flush=True)
        log_f.write(msg + "\n")

    log(f"{args.model} on {device} | {sum(p.numel() for p in model.parameters()) / 1e6:.0f}M params")
    shots = []
    if args.mode == "fewshot":
        shots = qwen.pick_shots(train, args.shots)
        log("shots:\n" + "\n".join(f"  {s['question']} -> {s['sql']}" for s in shots))
    elif args.eval_only:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, out_dir / "adapter").to(device).eval()
        log(f"loaded adapter {out_dir / 'adapter'}")
    else:
        model = qwen.train_lora(model, tok, schema, train, device, args.steps, args.batch, args.micro, log=log)
        model.save_pretrained(out_dir / "adapter")

    con = connect_readonly()
    results = {}
    for split, rows in split_rows(args.n).items():
        if args.splits and split not in args.splits:
            continue
        if args.smoke:
            rows = rows[:4]
        t0 = time.time()
        prompts = [qwen.prompt_text(schema, r["question"], shots) for r in rows]
        preds = qwen.generate(model, tok, prompts, device, batch_size=4 if args.smoke else 32)
        m = score_predictions(con, rows, preds)
        m["predictions"] = [{"id": r.get("id"), "question": r["question"], "pred": p} for r, p in zip(rows, preds)]
        results[split] = m
        lv = "  ".join(f"L{k} {100 * v['exec_acc']:.0f}%" for k, v in m["by_level"].items())
        log(f"{split:14s} n={m['n']:5d}  exec {100 * m['exec_acc']:5.1f}%  exact {100 * m['exact_match']:5.1f}%  "
            f"valid {100 * m['valid']:5.1f}%  | {lv}  ({time.time() - t0:.0f}s)")
    f = out_dir / "eval" / "nl2sql.json"
    old = json.loads(f.read_text()) if f.exists() else {}
    f.write_text(json.dumps({**old, **results}, indent=2))  # merge: re-scoring one split keeps the others
    log(f"wrote {out_dir / 'eval' / 'nl2sql.json'}")


if __name__ == "__main__":
    main()
