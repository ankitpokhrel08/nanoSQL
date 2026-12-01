"""Log-probability scoring: GPT-3's multiple-choice trick (Brown et al. 2020, §2.4).

GPT-3 answers a multiple-choice question by asking the model how likely each candidate is as a continuation of the
prompt, and picks the most likely one. The same score can rerank sampled SQL completions, and later (fine-tuning,
RL) it decides which of several candidates to keep.

    s = score(model, tok, device, prompt_ids, completion_ids)
    s["sum"]   = log P(completion | prompt) = sum over completion tokens of log p(token | everything before it)
    s["mean"]  = s["sum"] / number of completion tokens  (length-normalised: the sum is always more negative for
                 longer completions, so it favours short ones)
"""

import torch
import torch.nn.functional as F


@torch.no_grad()
def score(model, tok, device, prompt_ids: list[int], completion_ids: list[int]) -> dict:
    ids = (prompt_ids + completion_ids)[-model.cfg.block_size - 1:]
    n = len(completion_ids)
    assert 0 < n < len(ids), "completion must be non-empty and fit in the context with >= 1 prompt token"
    x = torch.tensor([ids[:-1]], dtype=torch.long, device=device)
    y = torch.tensor(ids[1:], dtype=torch.long, device=device)
    logits, _ = model(x)
    logp = F.log_softmax(logits[0].float(), dim=-1)  # (T, vocab): position t predicts token t + 1
    token_logp = logp[torch.arange(len(y)), y][-n:]  # keep only the predictions of completion tokens
    return {"sum": token_logp.sum().item(), "mean": token_logp.mean().item(), "n_tokens": n}
