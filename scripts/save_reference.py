"""Record a checkpoint's exact behaviour, so later code changes can prove they changed nothing.

    python scripts/save_reference.py      # M1 best.pt -> artifacts/fixtures/m1_reference.pt

Saved (computed on CPU in fp32, dropout off):
    inputs    (4, 256) token windows from val (fixed offsets, include <|endoftext|> boundaries)
    logits    (4, 256, vocab) fp32
    prompts   3 prompts, and gens: their 64-token greedy continuations
tests/test_reference.py reloads the checkpoint into the *current* code and checks both match.
"""

import argparse
from pathlib import Path

import numpy as np
import torch

from nanosql.paths import ARTIFACTS, CORPUS_DIR, RUNS_DIR
from nanosql.training.pretrain import git_commit, load_checkpoint

CKPT = RUNS_DIR / "pretrain" / "gpt2_sql" / "checkpoints" / "best.pt"
OUT = ARTIFACTS / "fixtures" / "m1_reference.pt"
PROMPTS = ["", "SELECT c.city", "SELECT name FROM customers WHERE"]
OFFSETS = [0, 10_000, 100_000, 400_000]


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, default=CKPT)
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()

    torch.manual_seed(0)
    model, tok, cfg, _ = load_checkpoint(args.ckpt, device="cpu")
    val = np.memmap(CORPUS_DIR / "val.sql_2048.bin", dtype=np.uint16, mode="r")  # tokenized by M1 training
    inputs = torch.stack([torch.from_numpy(val[o : o + cfg.block_size].astype(np.int64)) for o in OFFSETS])
    logits, _ = model(inputs)
    prompt_ids = [[tok.eot_id] + tok.encode(p) for p in PROMPTS]
    gens = [model.generate(torch.tensor([ids]), max_new_tokens=64, temperature=0)[0].tolist() for ids in prompt_ids]

    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"ckpt": str(args.ckpt), "commit": git_commit(), "inputs": inputs, "logits": logits.float(),
                "prompts": prompt_ids, "gens": gens}, args.out)
    print(f"wrote {args.out}")
    for p, g in zip(PROMPTS, gens):
        print(f"  {p!r:40s} -> {tok.decode(g[1:])[:90]!r}")


if __name__ == "__main__":
    main()
