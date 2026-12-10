"""Run M2 experiments: train every arm x seed from configs/arch/experiments.py, then evaluate each run.

    python scripts/ablate.py baseline E1 E2 E4a       # several experiments, in order
    python scripts/ablate.py E1 --smoke               # 20 steps, tiny batches: pipeline check only
    python scripts/ablate.py E6 --only L24            # a subset of arms (split an experiment across GPUs)

Per run (artifacts/runs/arch/<exp>/<arm>/s<seed>/):
    training         log.jsonl (val loss every 100 steps, tok/s, peak memory), checkpoints
    eval/metrics.json   % valid SQL on 500 samples           (scripts/evaluate.py)
    eval/length.json    val loss on positions 0-127 / 128-255 (scripts/eval_length.py)
    eval/icl/           ICL copying per snapshot, if the experiment sets icl=True (E4c)
    done                marker: finished runs are skipped, so an interrupted kernel can be resumed
Checkpoints are deleted after each experiment (except KEEP) so Kaggle outputs stay small.
"""

import argparse
import re
import runpy
import shutil
import subprocess
import sys

from nanosql.paths import ROOT, RUNS_DIR

EXP = runpy.run_path(str(ROOT / "configs" / "arch" / "experiments.py"))
SMOKE = dict(max_steps=20, eval_interval=10, eval_iters=2, batch_size=8, log_interval=5)


def sh(*cmd):
    print("$", " ".join(cmd), flush=True)
    subprocess.run([sys.executable, *cmd], cwd=ROOT, check=True)


def run_arm(exp: str, arm: str, flags: dict, seed: int, icl: bool, smoke: bool):
    name = f"arch/{exp}/{arm}/s{seed}"
    run = RUNS_DIR / name
    if (run / "done").exists():
        print(f"skip {name} (done)")
        return
    flags = {**flags, **(SMOKE if smoke else {})}
    if smoke and "checkpoint_steps" in flags:
        flags["checkpoint_steps"] = (10, 20)
    overrides = [f"--{k}={v!r}" for k, v in flags.items()]
    sh("scripts/train.py", "configs/arch/base.py", f"--run_name={name}", f"--seed={seed}", *overrides)
    ck = run / "checkpoints" / "best.pt"
    n = "20" if smoke else "500"
    sh("scripts/evaluate.py", str(ck), "--n", n, "--heldout", "0")
    sh("scripts/eval_length.py", str(ck), "--windows", "8" if smoke else "200")
    if icl:
        snaps = sorted((run / "checkpoints").glob("step_*.pt"))
        specs = [f"{p.stem}={p}" for p in snaps] + [f"best={ck}"]
        sh("scripts/icl_sweep.py", "--ckpt", *specs, "--ks", "0", "1", "--n", "10" if smoke else "100",
           "--out", str(run / "eval" / "icl"))
    (run / "done").write_text("ok\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("experiments", nargs="+", choices=list(EXP["EXPERIMENTS"]))
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--only", default=None, help="regex on arm names, e.g. L24 or post.*L24")
    args = ap.parse_args()
    for exp in args.experiments:
        spec = EXP["EXPERIMENTS"][exp]
        for arm, flags in spec["arms"].items():
            if args.only and not re.search(args.only, arm):
                continue
            flags = dict(flags)
            seeds = flags.pop("_seeds", spec["seeds"])
            for seed in seeds:
                run_arm(exp, arm, flags, seed, spec.get("icl", False), args.smoke)
        for ck_dir in (RUNS_DIR / "arch" / exp).glob("*/*/checkpoints"):
            if str(ck_dir.parent.relative_to(RUNS_DIR / "arch")) not in EXP["KEEP"]:
                shutil.rmtree(ck_dir)


if __name__ == "__main__":
    main()
