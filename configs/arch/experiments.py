"""M2 experiments: every arm is a set of flags on top of configs/arch/base.py.

    python scripts/ablate.py baseline E1 E2         # runs every arm x seed, then evaluates it

Run names: artifacts/runs/arch/<experiment>/<arm>/s<seed>/. Arms reuse each other where the plan says so:
E1, E2, E4a compare against `baseline`; E7 (capstone) = baseline gpt2 vs E5 llama_kv2 (3 seeds each) plus the
llama arms of E4b (length) and E4c (ICL).
"""

LLAMA = dict(use_rmsnorm=True, use_swiglu=True, d_ff=1024, use_rope=True, n_kv_head=2, bias=False)
BURSTY = dict(train_path="data/sql_corpus_bursty/train.txt", val_path="data/sql_corpus_bursty/val.txt",
              doc_format="docs", max_steps=1500, checkpoint_steps=tuple(range(100, 1501, 100)))
SEEDS2, SEEDS3 = (1337, 1338), (1337, 1338, 1339)

EXPERIMENTS = {
    "baseline": {"seeds": SEEDS3, "arms": {"gpt2": {}}},
    "E1": {"seeds": SEEDS2, "arms": {"rmsnorm": dict(use_rmsnorm=True)}},
    "E2": {"seeds": SEEDS2, "arms": {"swiglu": dict(use_swiglu=True, d_ff=1024)}},
    "E4a": {"seeds": SEEDS2, "arms": {"rope": dict(use_rope=True)}},
    # trained at 128, evaluated at 256 by scripts/eval_length.py (learned positions stop at 128)
    "E4b": {"seeds": SEEDS2, "arms": {
        "gpt2_b128": dict(block_size=128),
        "rope_b128": dict(block_size=128, use_rope=True),
        "llama_b128": dict(block_size=128, **LLAMA),
    }},
    # bursty data, snapshots every 100 steps -> ICL copying vs step (scripts/ablate.py runs the probe)
    "E4c": {"seeds": SEEDS2, "icl": True, "arms": {
        "gpt2_bursty": dict(BURSTY),
        "rope_bursty": dict(BURSTY, use_rope=True),
        "llama_bursty": dict(BURSTY, **LLAMA),
    }},
    "E5": {"seeds": SEEDS2, "arms": {
        "llama_kv6": dict(LLAMA, n_kv_head=6),
        "llama_kv3": dict(LLAMA, n_kv_head=3),
        "llama_kv2": dict(LLAMA, _seeds=SEEDS3),  # also the E7 capstone arm
        "llama_kv1": dict(LLAMA, n_kv_head=1),
        # uptraining (Ainslie 2023): pool the kv6 model's K/V heads into 2 groups, train 5% of the steps more
        "llama_kv6to2_uptrain": dict(LLAMA, _seeds=(1337,), init_from="runs/arch/E5/llama_kv6/s1337/checkpoints/best.pt",
                                     max_steps=100, warmup_steps=10, lr=1e-4, min_lr=6e-5, eval_interval=10),
    }},
    # why Pre-LN: {post, pre} x {warmup 200, 0} x {6, 24 layers}, 1 seed, per-layer gradient norms
    "E6": {"seeds": (1337,), "arms": {
        f"{norm}_wu{wu}_L{L}": dict(prenorm=norm == "pre", warmup_steps=wu, n_layer=L, log_layer_grad_norms=True)
        for L in (6, 24) for norm in ("post", "pre") for wu in (200, 0)
    }},
}

# E6b: why didn't Post-LN at 24 layers / no warmup fail? Remove GPT-2's scaled residual init (blocks no longer start
# near the identity), then also gradient clipping. Same 1 seed, no warmup, 24 layers.
EXPERIMENTS["E6b"] = {"seeds": (1337,), "arms": {
    f"{norm}_wu0_L24_plaininit{'_noclip' if noclip else ''}": dict(
        prenorm=norm == "pre", warmup_steps=0, n_layer=24, scaled_resid_init=False, log_layer_grad_norms=True,
        **({"grad_clip": 1e9} if noclip else {}))
    for noclip in (False, True) for norm in ("post", "pre")
}}

KEEP = {"baseline/gpt2/s1337", "E5/llama_kv2/s1337"}  # checkpoints kept for local inspection (others deleted)

BASE = "configs/arch/base.py"


def evals(run, ckpt, spec, smoke):
    """After each M2 run: % valid SQL, loss by position block, and (E4c) ICL copying per snapshot."""
    cmds = [["scripts/evaluate.py", ckpt, "--n", 20 if smoke else 500, "--heldout", 0],
            ["scripts/eval_length.py", ckpt, "--windows", 8 if smoke else 200]]
    if spec.get("icl"):
        snaps = sorted((run / "checkpoints").glob("step_*.pt"))
        specs = [f"{p.stem}={p}" for p in snaps] + [f"best={ckpt}"]
        cmds.append(["scripts/icl_sweep.py", "--ckpt", *specs, "--ks", 0, 1, "--n", 10 if smoke else 100,
                     "--out", run / "eval" / "icl"])
    return cmds
