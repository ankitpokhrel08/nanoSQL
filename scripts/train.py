"""Train a language model from a config file.

    python scripts/train.py configs/pretrain/gpt2_sql.py
    python scripts/train.py configs/pretrain/gpt2_sql.py --max_steps=300 --device=cpu   # overrides
"""

import argparse

from nanosql.training.pretrain import load_config, train


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    args, overrides = ap.parse_known_args()
    tcfg, mcfg = load_config(args.config, overrides)
    train(tcfg, mcfg)


if __name__ == "__main__":
    main()
