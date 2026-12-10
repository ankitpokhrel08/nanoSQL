"""M3 experiments (scripts/ablate.py --suite nl2sql ...). Every arm starts from configs/nl2sql/base.py.

    pretrain  the SQL-only corpus (as in M1/M2) with the new tokenizer: the starting point for the fine-tune arms
    E1        does SQL pretraining help?  scratch (pairs only) vs finetune (pretrain, then pairs)
    E2        does loss masking matter?   both E1 recipes with the loss on every token
    E3        does more size help?        ~25M params, both recipes (its own pretrain)
    M4        does English pretraining help? our 27M model pretrained on English (p1) or English + SQL (p2),
              then fine-tuned on exactly the M3 pairs (docs/milestones/m4-pretraining.md)
"""

SQL_CORPUS = dict(train_path="data/sql_corpus/train.txt", val_path="data/sql_corpus/val.txt", doc_format="lines",
                  batch_size=64, max_steps=2000)  # 64 x 256 tokens per step, as M2
PRETRAIN = "runs/nl2sql/pretrain/{arm}/s1337/checkpoints/best.pt"
BIG = dict(n_layer=8, n_head=8, d_model=512, n_kv_head=2, d_ff=1408)  # ~25M params (d_ff ~ 2/3 * 4 * 512)

# M4: the pretrained model's shape and tokenizer; fine-tuning uses a lower peak lr than pretraining
M4_MODEL = dict(BIG, tokenizer_path="tokenizers/v3_8192.json", block_size=512, use_sdpa=True)
M4_FT = dict(M4_MODEL, lr=1e-4, min_lr=1e-5, warmup_steps=50)
M4_CKPT = "runs/pretrain/{name}/checkpoints/last.pt"  # end of the cosine schedule

EXPERIMENTS = {
    "pretrain": {"seeds": (1337,), "arms": {"sql": dict(SQL_CORPUS), "sql_big": dict(SQL_CORPUS, **BIG)}},
    "E1": {"seeds": (1337, 1338), "arms": {
        "scratch": {},
        "finetune": dict(init_from=PRETRAIN.format(arm="sql")),
    }},
    "E2": {"seeds": (1337, 1338), "arms": {
        "scratch_nomask": dict(mask_prompt=False),
        "finetune_nomask": dict(init_from=PRETRAIN.format(arm="sql"), mask_prompt=False),
    }},
    "E3": {"seeds": (1337,), "arms": {
        "scratch_big": dict(BIG),
        "finetune_big": dict(BIG, init_from=PRETRAIN.format(arm="sql_big")),
    }},
    "M4": {"seeds": (1337, 1338), "arms": {
        "p1_english": dict(M4_FT, init_from=M4_CKPT.format(name="m4_english")),
        "p2_mix": dict(M4_FT, init_from=M4_CKPT.format(name="m4_mix")),
    }},
}

BASE = "configs/nl2sql/base.py"
KEEP = "all"  # every final model is kept (weights only): test-human is scored later, locally


def evals(run, ckpt, spec, smoke):
    if "pretrain" in str(run):
        return []  # a SQL-only model can't answer questions; it's only a starting point
    return [["scripts/eval_nl2sql.py", ckpt, "--n", 30 if smoke else 1000]]
