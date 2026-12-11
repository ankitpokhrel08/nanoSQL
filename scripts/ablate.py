"""Run a suite of experiments: train every arm x seed, then evaluate each run.

    python scripts/ablate.py baseline E1 E2 E4a                 # M2 suite (configs/arch/experiments.py)
    python scripts/ablate.py --suite nl2sql pretrain E1         # M3 suite (configs/nl2sql/experiments.py)
    python scripts/ablate.py E1 --smoke                         # 20 steps, tiny batches: pipeline check only
    python scripts/ablate.py E6 --only L24                      # a subset of arms (split across GPUs)

A suite file (configs/<suite>/experiments.py) defines:
    EXPERIMENTS  {name: {"seeds": (...), "arms": {arm: {config overrides}}}}; an arm may set _seeds
    BASE         the base config every arm starts from
    evals(run, ckpt, spec, smoke) -> list of script argv lists, run after training
    KEEP         run names whose checkpoints are kept; "all" keeps every best.pt (without optimizer state)

Per run (artifacts/runs/<suite>/<exp>/<arm>/s<seed>/): training outputs, eval/ outputs, and a `done` marker:
finished runs are skipped, so an interrupted kernel can be resumed.
"""

import argparse
import re
import runpy
import shutil
import subprocess
import sys

import torch

from nanosql.paths import ROOT, RUNS_DIR

SMOKE = dict(max_steps=20, eval_interval=10, eval_iters=2, batch_size=8, log_interval=5)


def sh(*cmd):
    print("$", " ".join(cmd), flush=True)
    subprocess.run([sys.executable, *cmd], cwd=ROOT, check=True)


def slim(ckpt):
    """Drop the optimizer state (2/3 of the file): enough for evaluation and fine-tuning."""
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    ck["optimizer"] = None
    torch.save(ck, ckpt)


def run_arm(suite: dict, suite_name: str, exp: str, arm: str, flags: dict, seed: int, spec: dict, smoke: bool):
    name = f"{suite_name}/{exp}/{arm}/s{seed}"
    run = RUNS_DIR / name
    if (run / "done").exists():
        print(f"skip {name} (done)")
        return
    flags = {**flags, **(SMOKE if smoke else {})}
    if smoke and "checkpoint_steps" in flags:
        flags["checkpoint_steps"] = (10, 20)
    overrides = [f"--{k}={v!r}" for k, v in flags.items()]
    sh("scripts/train.py", suite["BASE"], f"--run_name={name}", f"--seed={seed}", *overrides)
    ck = run / "checkpoints" / "best.pt"
    for argv in suite["evals"](run, ck, spec, smoke):
        sh(*map(str, argv))
    (run / "done").write_text("ok\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("experiments", nargs="+")
    ap.add_argument("--suite", default="arch", help="configs/<suite>/experiments.py")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--only", default=None, help="regex on arm names, e.g. L24 or post.*L24")
    args = ap.parse_args()
    suite = runpy.run_path(str(ROOT / "configs" / args.suite / "experiments.py"))
    unknown = set(args.experiments) - set(suite["EXPERIMENTS"])
    if unknown:
        raise SystemExit(f"unknown experiments {sorted(unknown)}; {args.suite} has {list(suite['EXPERIMENTS'])}")
    for exp in args.experiments:
        spec = suite["EXPERIMENTS"][exp]
        for arm, flags in spec["arms"].items():
            if args.only and not re.search(args.only, arm):
                continue
            flags = dict(flags)
            seeds = flags.pop("_seeds", spec["seeds"])
            for seed in seeds:
                run_arm(suite, args.suite, exp, arm, flags, seed, spec, args.smoke)
        for ck_dir in (RUNS_DIR / args.suite / exp).glob("*/*/checkpoints"):
            if not (ck_dir.parent / "done").exists():
                continue  # still training (another GPU's process may be writing it): leave it alone
            name = str(ck_dir.parent.relative_to(RUNS_DIR / args.suite))
            if args.only and not re.search(args.only, name.split("/")[1]):
                continue  # another process (other GPU) owns these arms and cleans them up itself
            if suite["KEEP"] == "all":
                for f in ck_dir.glob("*.pt"):
                    f.unlink() if f.name != "best.pt" else slim(f)
            elif name not in suite["KEEP"]:
                shutil.rmtree(ck_dir)


if __name__ == "__main__":
    main()
