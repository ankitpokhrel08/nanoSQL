"""Reinforcement learning on execution results: GRPO (Shao et al. 2024, DeepSeekMath) for text-to-SQL (M7).

Fine-tuning so far (train_lora) copied the gold SQL:  loss = -log p(gold SQL | question).
GRPO learns from the model's OWN answers, graded by running them:

    for each step:
        take Q questions; sample G answers to each (temperature 1)
        reward  = 1 if the answer returns the gold rows, else 0        (the same grader as every eval)
        advantage of answer i = (r_i - mean of its group) / std of its group
            3 of 8 right -> right answers +1.29, wrong ones -0.77; all right or all wrong -> 0 (no signal, skipped)
        loss = -advantage * mean log p(answer tokens)   +   beta * KL(model || starting model)
        one optimizer step on the LoRA weights

Same LoRA, same optimizer as fine-tuning: only the training signal changes. Answers better than the model's usual
attempt at a question become more likely, worse ones less likely, so the right answer the model can already find
in 8 tries (the voting "oracle") moves towards its first try.

Details:
  - One update per batch of fresh samples (on-policy), so PPO's probability ratio is exactly 1 and its clipping
    does nothing; plain -A * log p is the same gradient.
  - KL: the k3 estimator per token, exp(ref - logp) - (ref - logp) - 1 (>= 0). The reference is the STARTING
    adapter (where fine-tuning left us), loaded a second time as a frozen LoRA named "ref" on the same base: one
    copy of the base weights, two small adapters, switched per forward pass. (Switching the adapter off would make
    the reference the untrained base, and the KL term would pull the model back towards 20% accuracy.)
  - Answers are re-tokenised as `sql + <eos>` (exactly the training format of train_lora) instead of reusing the
    sampled token ids: the SQL is cut at the first newline like every eval, and re-encoding gives the same tokens in
    practice because SFT trained on this tokenisation.
  - Questions whose gold result is empty are skipped by the caller: any query returning nothing would score 1
    (reward hacking).
"""

import math
import random
import time

import torch

from nanosql.pretrained import qwen


def _answer_logps(model, tok, prompts: list[str], answers: list[str], device: str):
    """-> (per-token log p of each answer under model [B, L], mask [B, L]) for prompt + answer + eos."""
    batch = [_encode(tok, p, a) for p, a in zip(prompts, answers)]
    ids, labels, mask = qwen.collate(batch, tok.pad_token_id, device)
    cuda = device == "cuda"
    with torch.autocast("cuda", dtype=torch.float16, enabled=cuda):
        logits = model(input_ids=ids, attention_mask=mask).logits[:, :-1].float()
    tgt = labels[:, 1:]
    amask = (tgt != qwen.IGNORE).float()
    logp = torch.log_softmax(logits, -1).gather(-1, tgt.clamp(min=0).unsqueeze(-1)).squeeze(-1)
    return logp * amask, amask


def _encode(tok, prompt: str, sql: str):
    p = tok(prompt, add_special_tokens=False)["input_ids"]
    a = tok(sql, add_special_tokens=False)["input_ids"] + [tok.eos_token_id]
    return p + a, [qwen.IGNORE] * len(p) + a


def advantages(rewards: list[float], eps: float = 1e-4) -> list[float] | None:
    """Group-relative advantage. None when every answer got the same reward: nothing to learn from this question."""
    m = sum(rewards) / len(rewards)
    sd = math.sqrt(sum((r - m) ** 2 for r in rewards) / len(rewards))
    if sd < eps:
        return None
    return [(r - m) / (sd + eps) for r in rewards]


def train_grpo(model, tok, rows: list[dict], reward_fn, device: str, steps: int, questions: int = 16, group: int = 8,
               micro: int = 8, lr: float = 2e-5, beta: float = 0.04, temperature: float = 1.0, max_new: int = 128,
               warmup: int = 10, log=print, seed: int = 0, max_hours: float = 0, save_fn=None, save_every: int = 50):
    """model: a PeftModel whose "default" LoRA is trainable (the SFT adapter, is_trainable=True) and, if beta > 0,
    a frozen copy of it named "ref" (model.load_adapter(path, adapter_name="ref")).
    rows: [{prompt, ...}]; reward_fn(row, sql) -> float. Returns the model (LoRA updated in place)."""
    rng = random.Random(seed)
    params = [p for p in model.parameters() if p.requires_grad]
    for p in params:
        p.data = p.data.float()  # fp32 adapters under fp16 autocast, as in train_lora
    for m in model.modules():  # no dropout: the policy and reference passes must see the same network
        if isinstance(m, torch.nn.Dropout):
            m.p = 0.0
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    cuda = device == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=cuda)
    order = list(range(len(rows)))
    rng.shuffle(order)
    pos, t0, step = 0, time.time(), 0
    hist = {"reward": [], "signal": [], "kl": []}
    while step < steps:
        # ---- 1. sample G answers per question with the current policy
        batch_rows = []
        for _ in range(questions):
            if pos == len(order):
                rng.shuffle(order)
                pos = 0
            batch_rows.append(rows[order[pos]])
            pos += 1
        model.eval()
        samples = qwen.sample(model, tok, [r["prompt"] for r in batch_rows], device, n=group,
                              temperature=temperature, batch_size=max(1, 64 // group), max_new=max_new,
                              seed=seed * 100003 + step)
        # ---- 2. grade by execution, 3. group-relative advantages
        items, rewards_all, n_signal = [], [], 0
        for r, outs in zip(batch_rows, samples):
            rw = [reward_fn(r, s) for s in outs]
            rewards_all += rw
            adv = advantages(rw)
            if adv is None:
                continue
            n_signal += 1
            items += [(r["prompt"], s, a) for s, a in zip(outs, adv)]
        # ---- 4. policy-gradient loss + KL to the starting model, accumulated over micro-batches
        model.train()
        lr_now = lr * min(1.0, (step + 1) / warmup)
        for g in opt.param_groups:
            g["lr"] = lr_now
        kl_sum, n_tok = 0.0, 0
        for b in range(0, len(items), micro):
            chunk = items[b : b + micro]
            prompts, answers, adv = zip(*chunk)
            logp, amask = _answer_logps(model, tok, list(prompts), list(answers), device)
            if beta > 0:
                with torch.no_grad():
                    model.set_adapter("ref")
                    ref, _ = _answer_logps(model, tok, list(prompts), list(answers), device)
                    model.set_adapter("default")
                for p in params:  # set_adapter also flips requires_grad: keep exactly the default LoRA trainable
                    p.requires_grad_(True)
                d = (ref - logp) * amask
                kl = (torch.exp(d) - d - 1) * amask
            else:
                kl = torch.zeros_like(logp)
            a = torch.tensor(adv, device=device).unsqueeze(1)
            per_seq = ((-a * logp + beta * kl) * amask).sum(1) / amask.sum(1).clamp(min=1)
            loss = per_seq.sum() / len(items)  # mean over every answer of the step
            scaler.scale(loss).backward()
            kl_sum += float(kl.detach().sum())
            n_tok += int(amask.sum())
        if items:
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            scaler.step(opt)
            scaler.update()
        opt.zero_grad(set_to_none=True)
        hist["reward"].append(sum(rewards_all) / len(rewards_all))
        hist["signal"].append(n_signal / questions)
        hist["kl"].append(kl_sum / max(1, n_tok))
        if step % 5 == 0 or step == steps - 1:
            w = lambda k: sum(hist[k][-10:]) / len(hist[k][-10:])
            dt = time.time() - t0
            log(f"step {step:4d} | reward {w('reward'):.3f} | questions with signal {100 * w('signal'):3.0f}% | "
                f"kl {w('kl'):.4f} | lr {lr_now:.1e} | {dt / (step + 1):.0f} s/step | "
                f"eta {dt / (step + 1) * (steps - step - 1) / 60:.0f} min")
        if max_hours and step == 4:
            fit = int(max_hours * 3600 / ((time.time() - t0) / 5))
            if fit < steps:
                log(f"time budget {max_hours} h: {steps} steps won't fit, training {fit} steps instead")
                steps = fit
        step += 1
        if save_fn and step % save_every == 0:
            save_fn(model)
    model.eval()
    return model, hist
