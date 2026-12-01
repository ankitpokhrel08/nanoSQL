"""Does the model's own log-probability pick out the completions that execute? (GPT-3's multiple-choice trick)

For each held-out val query: give the first half, sample n completions, score each with the mean token log-prob
(see src/nanosql/evaluation/scoring.py), and compare how often the top-ranked one executes vs a random pick.

    python scripts/rerank.py artifacts/runs/pretrain/gpt2_sql_eval500/checkpoints/best.pt --prompts 200 --n 5
"""

import argparse
import json
import random
from pathlib import Path

import torch

from nanosql.evaluation.icl import complete_many
from nanosql.evaluation.scoring import score
from nanosql.evaluation.sql_validity import classify_level, connect_readonly, execute
from nanosql.paths import ARTIFACTS, CORPUS_DIR
from nanosql.training.pretrain import load_checkpoint

OUT = ARTIFACTS / "experiments" / "rerank"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt", type=Path)
    ap.add_argument("--prompts", type=int, default=200)
    ap.add_argument("--n", type=int, default=5, help="completions per prompt")
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--label", default="m1_final", help="output name: artifacts/experiments/rerank/<label>.json")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    model, tok, _, device = load_checkpoint(args.ckpt)
    con = connect_readonly()
    val = (CORPUS_DIR / "val.txt").read_text().splitlines()
    val = random.Random(args.seed).sample(val, args.prompts)

    rows = []
    for q in val:
        ids = tok.encode(q)
        prompt = [tok.eot_id] + ids[: max(1, len(ids) // 2)]
        prefix = tok.decode(prompt[1:])
        cands = []
        for c in complete_many(model, tok, device, prompt, args.n, max_new=model.cfg.block_size - len(prompt),
                                   temperature=args.temperature):
            comp_ids = tok.encode(c) + [tok.eot_id]  # include the end token: "is the query finished here?"
            s = score(model, tok, device, prompt, comp_ids)
            cands.append({"completion": c, "valid": execute(con, prefix + c)[0], "exact": prefix + c == q, **s})
        rows.append({"gold": q, "prefix": prefix, "level": classify_level(q), "cands": cands})

    def rate(pick):  # share of prompts where the picked candidate executes
        return sum(pick(r["cands"])["valid"] for r in rows) / len(rows)

    res = {
        "ckpt": str(args.ckpt), "temperature": args.temperature, "prompts": len(rows), "n": args.n,
        "random_pick": sum(sum(c["valid"] for c in r["cands"]) / args.n for r in rows) / len(rows),  # expected
        "top_mean_logprob": rate(lambda cs: max(cs, key=lambda c: c["mean"])),
        "top_sum_logprob": rate(lambda cs: max(cs, key=lambda c: c["sum"])),
        "bottom_mean_logprob": rate(lambda cs: min(cs, key=lambda c: c["mean"])),
        "oracle_any_valid": sum(any(c["valid"] for c in r["cands"]) for r in rows) / len(rows),
        "mixed_prompts": sum(0 < sum(c["valid"] for c in r["cands"]) < args.n for r in rows),
    }
    # among prompts with both valid and invalid candidates: how often does the top-ranked one execute?
    mixed = [r for r in rows if 0 < sum(c["valid"] for c in r["cands"]) < args.n]
    if mixed:
        res["mixed_random"] = sum(sum(c["valid"] for c in r["cands"]) / args.n for r in mixed) / len(mixed)
        res["mixed_top_mean"] = sum(max(r["cands"], key=lambda c: c["mean"])["valid"] for r in mixed) / len(mixed)
    valid_lp = [c["mean"] for r in rows for c in r["cands"] if c["valid"]]
    invalid_lp = [c["mean"] for r in rows for c in r["cands"] if not c["valid"]]
    res["mean_logprob_valid"] = sum(valid_lp) / max(len(valid_lp), 1)
    res["mean_logprob_invalid"] = sum(invalid_lp) / max(len(invalid_lp), 1) if invalid_lp else None
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{args.label}.json").write_text(json.dumps({**res, "rows": rows}, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
