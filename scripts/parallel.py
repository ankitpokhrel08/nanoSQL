"""Run commands side by side, one GPU each (Kaggle sessions have 2 T4s), with prefixed output.

    python scripts/parallel.py "python scripts/train.py configs/pretrain/m4_english.py" \
                               "python scripts/train.py configs/pretrain/m4_mix.py"

Command i gets CUDA_VISIBLE_DEVICES=i and its lines are prefixed with [i]. Exits non-zero if any command fails
(a plain `a & b & wait` in a shell reports success even when both crash).
"""

import os
import subprocess
import sys
import threading


def main():
    cmds = sys.argv[1:]
    procs = []
    for i, cmd in enumerate(cmds):
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(i), PYTHONUNBUFFERED="1")
        p = subprocess.Popen(cmd, shell=True, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        procs.append(p)

        def pump(p=p, i=i):
            for line in p.stdout:
                print(f"[{i}] {line}", end="", flush=True)

        threading.Thread(target=pump, daemon=True).start()
    codes = [p.wait() for p in procs]
    print(f"exit codes: {codes}", flush=True)
    sys.exit(max(codes))


if __name__ == "__main__":
    main()
