"""Track B: a pretrained model (Qwen2.5-0.5B) on the exact M3 task, as a control (M3.5).

Question it answers: is M3's bottleneck English knowledge, or the M3 fine-tuning data? Qwen already knows English
(and some SQL), so if it generalises much better from the SAME 31.5k pairs, English is what our model lacks.

Same content as the M3 prompt (full schema + question -> SQL). The markers are plain text: Qwen's vocabulary has no
<|schema|> token, and adding one would need a new embedding row trained from scratch (LoRA doesn't train embeddings).

    ### Schema
    customers(id, name, city, signup_date)
    ...
    ### Question
    give me top 10 rows of highest salary
    ### SQL
    SELECT * FROM employees ORDER BY salary DESC LIMIT 10<eos>

Two recipes:
    few-shot   3 fixed M3 training examples in the prompt, no training (GPT-3-style prompting)
    LoRA       r=16 adapters on attention + MLP, trained on the M3 pairs; loss on the SQL tokens only; base frozen
"""

import math
import random
import time

import torch

DEFAULT_MODEL = "Qwen/Qwen2.5-0.5B"
LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
IGNORE = -100


def prompt_text(schema: str, question: str, shots: list[dict] = ()) -> str:
    """Schema once, then optional solved examples, then the open question."""
    parts = [f"### Schema\n{schema}\n"]
    for s in shots:
        parts.append(f"### Question\n{s['question']}\n### SQL\n{s['sql']}\n")
    parts.append(f"### Question\n{question}\n### SQL\n")
    return "\n".join(parts)


def pick_shots(train_rows: list[dict], k: int = 3, seed: int = 0) -> list[dict]:
    """k training examples from k different levels (1, 2, 3...): fixed for every question."""
    rng = random.Random(seed)
    shots = []
    for level in range(1, k + 1):
        shots.append(rng.choice([r for r in train_rows if r["level"] == level]))
    return shots


def load(model_name: str = DEFAULT_MODEL, device: str = "cuda", half: bool | None = None):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_name)
    tok.padding_side = "left"  # generation: prompts end where new tokens begin
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    # fp16 weights on the GPU (T4: no fast bf16); fp32 on CPU / Apple GPU for local checks unless half=True
    # (the app: half the memory, so several models fit side by side on a laptop)
    dtype = torch.float16 if (device == "cuda" if half is None else half) else torch.float32
    model = AutoModelForCausalLM.from_pretrained(model_name, dtype=dtype).to(device)
    return model, tok


@torch.no_grad()
def generate(model, tok, prompts: list[str], device: str, batch_size: int = 32, max_new: int = 128) -> list[str]:
    """Greedy, batched with left padding. The SQL is one line, so the answer is cut at the first newline."""
    model.eval()
    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))  # similar lengths per batch: less padding
    res = [None] * len(prompts)
    for b in range(0, len(order), batch_size):
        idx = order[b : b + batch_size]
        enc = tok([prompts[i] for i in idx], return_tensors="pt", padding=True).to(device)
        gen = model.generate(**enc, max_new_tokens=max_new, do_sample=False, pad_token_id=tok.pad_token_id)
        for i, row in zip(idx, gen[:, enc["input_ids"].shape[1]:]):
            res[i] = tok.decode(row, skip_special_tokens=True).split("\n")[0].strip()
    return res


@torch.no_grad()
def sample(model, tok, prompts: list[str], device: str, n: int = 8, temperature: float = 0.7, batch_size: int = 8,
           max_new: int = 128, seed: int = 0) -> list[list[str]]:
    """n sampled answers per prompt (for execution voting). Same cut at the first newline as generate()."""
    model.eval()
    torch.manual_seed(seed)
    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
    res = [None] * len(prompts)
    for b in range(0, len(order), batch_size):
        idx = order[b : b + batch_size]
        enc = tok([prompts[i] for i in idx], return_tensors="pt", padding=True).to(device)
        gen = model.generate(**enc, max_new_tokens=max_new, do_sample=True, temperature=temperature, top_p=0.95,
                             num_return_sequences=n, pad_token_id=tok.pad_token_id)
        outs = [tok.decode(row, skip_special_tokens=True).split("\n")[0].strip()
                for row in gen[:, enc["input_ids"].shape[1]:]]
        for j, i in enumerate(idx):
            res[i] = outs[j * n : (j + 1) * n]
    return res


def encode_example(tok, schema: str, question: str, sql: str) -> tuple[list[int], list[int]]:
    """-> (input ids, labels). Labels are IGNORE on the prompt: the loss is on the SQL and the end token only."""
    p = tok(prompt_text(schema, question), add_special_tokens=False)["input_ids"]
    a = tok(sql, add_special_tokens=False)["input_ids"] + [tok.eos_token_id]
    return p + a, [IGNORE] * len(p) + a


def collate(batch: list[tuple[list[int], list[int]]], pad_id: int, device: str):
    """Right padding for training (padding targets are IGNORE, attention_mask hides padding)."""
    L = max(len(x) for x, _ in batch)
    ids = torch.full((len(batch), L), pad_id, dtype=torch.long)
    labels = torch.full((len(batch), L), IGNORE, dtype=torch.long)
    mask = torch.zeros((len(batch), L), dtype=torch.long)
    for r, (x, y) in enumerate(batch):
        ids[r, : len(x)] = torch.tensor(x)
        labels[r, : len(y)] = torch.tensor(y)
        mask[r, : len(x)] = 1
    return ids.to(device), labels.to(device), mask.to(device)


def train_lora(model, tok, schema: str, train_rows: list[dict], device: str, steps: int, batch: int = 128,
               micro: int = 16, lr: float = 2e-4, warmup: int = 100, r: int = 16, log=print, seed: int = 0,
               grad_ckpt: bool = False, max_hours: float = 0):
    """LoRA on attention + MLP. `steps` x `batch` examples, the same example budget as the M3 recipe.
    fp16 base weights; adapters kept in fp32 and trained under fp16 autocast + GradScaler (as our T4 runs).
    grad_ckpt: recompute activations in the backward pass (bigger models fit a T4's 15 GB, ~30% slower).
    max_hours: after 10 steps, if the run would take longer, cut `steps` to fit (the cosine schedule follows), so a
    slow big model still finishes inside Kaggle's 12 h session instead of losing everything."""
    from peft import LoraConfig, get_peft_model

    torch.manual_seed(seed)
    if grad_ckpt:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
        model.config.use_cache = False
    model = get_peft_model(model, LoraConfig(r=r, lora_alpha=2 * r, lora_dropout=0.05, target_modules=LORA_TARGETS,
                                             task_type="CAUSAL_LM"))
    for p in model.parameters():
        if p.requires_grad:
            p.data = p.data.float()
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_all = sum(p.numel() for p in model.parameters())
    log(f"LoRA r={r}: {n_train / 1e6:.2f}M trainable of {n_all / 1e6:.0f}M ({100 * n_train / n_all:.2f}%)")

    # a row may carry its own schema (M5: every Spider question has its database's schema); else the shared one
    data = [encode_example(tok, r_.get("schema", schema), r_["question"], r_["sql"]) for r_ in train_rows]
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    cuda = device == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=cuda)
    rng = random.Random(seed)
    accum = batch // micro
    model.train()
    t0, toks = time.time(), 0
    step = 0
    while step < steps:
        lr_now = lr * min(1.0, (step + 1) / warmup) * 0.5 * (1 + math.cos(math.pi * min(1.0, step / steps)))
        for g in opt.param_groups:
            g["lr"] = lr_now
        for _ in range(accum):
            ids, labels, mask = collate([data[rng.randrange(len(data))] for _ in range(micro)], tok.pad_token_id, device)
            with torch.autocast("cuda", dtype=torch.float16, enabled=cuda):
                loss = model(input_ids=ids, attention_mask=mask, labels=labels).loss
            scaler.scale(loss / accum).backward()
            toks += int(mask.sum())
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        scaler.step(opt)
        scaler.update()
        opt.zero_grad(set_to_none=True)
        if step % 25 == 0 or step == steps - 1:
            dt = time.time() - t0
            log(f"step {step:5d} | loss {loss.item():.4f} | lr {lr_now:.2e} | {toks / dt:,.0f} tok/s | "
                f"eta {dt / (step + 1) * (steps - step - 1) / 60:.0f} min")
        if max_hours and step == 9:
            fit = int(max_hours * 3600 / ((time.time() - t0) / 10))
            if fit < steps:
                log(f"time budget {max_hours} h: {steps} steps won't fit, training {fit} steps instead")
                steps = fit
        step += 1
    model.eval()
    return model
