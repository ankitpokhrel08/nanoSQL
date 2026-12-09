"""In-context copying K-sweep (mini GPT-3 Fig 1.2). See src/nanosql/evaluation/icl.py for the probe.

    python scripts/icl_sweep.py --ckpt m1_final=artifacts/runs/.../best.pt --sep eot newline
    python scripts/icl_sweep.py --plot          # one chart from every saved result

Results: artifacts/experiments/icl/<label>.<sep>.json, chart: artifacts/experiments/icl/icl.png
"""

import argparse
import json
from pathlib import Path

import torch

from nanosql.evaluation.icl import city_sweep
from nanosql.evaluation.sql_validity import connect_readonly
from nanosql.paths import ARTIFACTS
from nanosql.training.pretrain import load_checkpoint

OUT = ARTIFACTS / "experiments" / "icl"
LABELS = {  # label -> legend text, in plot order
    "m1_step500": "M1 at step 500",
    "m1_final": "M1 final (5000 steps)",
    "bursty_step500": "bursty data at step 500",
    "bursty_final": "bursty data (1500 steps)",
}


def run(args):
    con = connect_readonly()
    cities = [r[0] for r in con.execute("SELECT DISTINCT city FROM customers ORDER BY city")]
    for spec in args.ckpt:
        label, path = spec.split("=", 1)
        model, tok, _, device = load_checkpoint(path)
        for sep in args.sep:
            torch.manual_seed(args.seed)
            res = city_sweep(model, tok, device, con, cities, ks=args.ks, n=args.n, sep=sep)
            res["ckpt"] = path
            args.out.mkdir(parents=True, exist_ok=True)
            (args.out / f"{label}.{sep}.json").write_text(json.dumps(res, indent=2))
            line = "  ".join(f"K={k}: {100 * v['pick_rate']:5.1f}%" for k, v in res["summary"].items())
            print(f"{label:14s} sep={sep:7s} picks context city  {line}")


def plot():
    from nanosql.viz import AQUA, BLUE, INK2, ORANGE, YELLOW, label_end, legend, save, setup, style

    colors = dict(zip(LABELS, [BLUE, ORANGE, YELLOW, AQUA]))  # bursty final = aqua (slot 3), step 500 = yellow (slot 4)
    fig, axes = setup(1, 2, figsize=(13, 4.8))
    titles = {"eot": "Examples separated by <|endoftext|>", "newline": "Examples separated by a newline"}
    for ax, sep in zip(axes[0], ("eot", "newline")):
        style(ax, titles[sep])
        for label, name in LABELS.items():
            f = OUT / f"{label}.{sep}.json"
            if not f.exists():
                continue
            s = json.loads(f.read_text())["summary"]
            ks = [int(k) for k in s]
            xs = range(len(ks))
            y = [100 * s[str(k)]["pick_rate"] for k in ks]
            ax.fill_between(xs, [100 * s[str(k)]["min"] for k in ks], [100 * s[str(k)]["max"] for k in ks],
                            color=colors[label], alpha=0.12, linewidth=0)
            ax.plot(xs, y, color=colors[label], linewidth=2, marker="o", markersize=6, markeredgecolor="#fcfcfb",
                    label=name)
            if label == "bursty_final":  # one direct label: the line that moves
                label_end(ax, xs[-1], y[-1], f"{y[-1]:.0f}%", colors[label])
        ax.set_xticks(xs, [str(k) for k in ks])
        ax.set_xlabel("K = in-context examples with the same city", color=INK2, fontsize=9)
        ax.set_ylabel("% completions that pick the context city", color=INK2, fontsize=9)
        ax.set_ylim(0, 105)
        ax.set_xlim(-0.2, len(ks) - 0.5)
    legend(axes[0][0], loc="center left", bbox_to_anchor=(0.0, 0.62))
    axes[0][0].text(0.99, 0.02, "band = range over the 8 cities; K = 0 is the model's prior",
                    transform=axes[0][0].transAxes, ha="right", fontsize=8, color=INK2)
    save(fig, OUT / "icl.png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", nargs="*", default=[], help="label=path; labels: " + ", ".join(LABELS))
    ap.add_argument("--sep", nargs="+", default=["eot", "newline"], choices=["eot", "newline"])
    ap.add_argument("--ks", type=int, nargs="+", default=[0, 1, 2, 4, 8])
    ap.add_argument("--n", type=int, default=200, help="samples per (K, city)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--plot", action="store_true")
    ap.add_argument("--out", type=Path, default=OUT, help="where the <label>.<sep>.json results go")
    args = ap.parse_args()
    if args.ckpt:
        run(args)
    if args.plot:
        plot()


if __name__ == "__main__":
    main()
