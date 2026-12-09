"""Length generalisation (E4b): val loss per position block, including positions the model never trained on.

    python scripts/eval_length.py <ckpt>              # -> <run>/eval/length.json

The model is rebuilt with block_size = 256 regardless of what it trained at. RoPE needs nothing new for longer
inputs (rotation angles are computed for any position), so a model trained at 128 can be scored at 129-256.
Learned position embeddings have no row for position 128+, so those models are scored on 0-127 only (N/A beyond).
"""

import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from nanosql.model.config import GPTConfig
from nanosql.model.gpt import GPT
from nanosql.paths import CORPUS_DIR
from nanosql.training.pretrain import pick_device

EVAL_LEN = 256


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt", type=Path)
    ap.add_argument("--windows", type=int, default=200, help="val windows of 256 tokens")
    args = ap.parse_args()

    device = pick_device("auto")
    ck = torch.load(args.ckpt, map_location=device, weights_only=False)
    trained = GPTConfig(**ck["model_cfg"])
    length = EVAL_LEN if trained.use_rope else trained.block_size
    model = GPT(replace(trained, block_size=max(length, trained.block_size))).to(device).eval()
    sd = {k: v for k, v in ck["model"].items() if not k.endswith("attn.mask")}  # mask buffer is size-specific
    missing, unexpected = model.load_state_dict(sd, strict=False)
    assert not unexpected and all(k.endswith("attn.mask") for k in missing), (missing, unexpected)

    val = np.memmap(CORPUS_DIR / "val.sql_2048.bin", dtype=np.uint16, mode="r")
    starts = np.random.default_rng(0).integers(0, len(val) - EVAL_LEN - 1, args.windows)
    per_pos = torch.zeros(length, device=device)
    for i in range(0, len(starts), 50):
        x = torch.stack([torch.from_numpy(val[s : s + length + 1].astype(np.int64)) for s in starts[i : i + 50]]).to(device)
        logits, _ = model(x[:, :-1])
        ce = F.cross_entropy(logits.transpose(1, 2), x[:, 1:], reduction="none")  # (B, length)
        per_pos += ce.sum(0)
    per_pos = (per_pos / len(starts)).tolist()
    res = {"trained_block_size": trained.block_size, "use_rope": trained.use_rope, "eval_len": length,
           "loss_0_127": float(np.mean(per_pos[:128])),
           "loss_128_255": float(np.mean(per_pos[128:256])) if length > 128 else None,
           "per_position": per_pos}
    out = args.ckpt.parent.parent / "eval"
    out.mkdir(parents=True, exist_ok=True)
    (out / "length.json").write_text(json.dumps(res))
    b = res["loss_128_255"]
    print(f"trained at {trained.block_size}: loss pos 0-127 {res['loss_0_127']:.4f} | 128-255 "
          + (f"{b:.4f}" if b is not None else "N/A (learned positions end at 128)"))


if __name__ == "__main__":
    main()
