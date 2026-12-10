"""Config-driven language-model pretraining loop (CLI: scripts/train.py).

Writes to artifacts/runs/<run_name>/:
    config.json             resolved config + device + commit hash
    log.jsonl               one JSON line per log/eval event (for plots)
    checkpoints/{best,last}.pt + step_NNNNNN.pt for each of checkpoint_steps (weights only)
    samples/<step>.txt      generated SQL at each SQL eval
"""

import json
import math
import os
import random
import runpy
import subprocess
import time
from contextlib import nullcontext
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import numpy as np
import torch

from nanosql.model.config import GPTConfig
from nanosql.model.gpt import GPT
from nanosql.paths import ROOT, RUNS_DIR, artifact
from nanosql.tokenizer.bpe import BPETokenizer


@dataclass
class TrainConfig:
    run_name: str = "run"
    seed: int = 1337
    device: str = "auto"
    # paths are relative to artifacts/ (see nanosql/paths.py)
    train_path: str = "data/sql_corpus/train.txt"
    val_path: str = "data/sql_corpus/val.txt"
    # "lines": one query per line, eot between | "docs": documents separated by a blank line, eot between
    # (a document may hold several newline-separated queries) | "text": one stream
    # "nl2sql": jsonl of (question, SQL) examples, one per batch row, loss masked to the SQL (training/examples.py)
    doc_format: str = "lines"
    mask_prompt: bool = True  # nl2sql only: False = loss on every token, schema and question included (M3 E2)
    tokenizer_path: str = "tokenizers/sql_2048.json"
    batch_size: int = 64
    grad_accum: int = 1
    lr: float = 6e-4
    min_lr: float = 6e-5
    weight_decay: float = 0.1
    betas: tuple = (0.9, 0.95)
    warmup_steps: int = 200
    max_steps: int = 5000
    grad_clip: float = 1.0
    eval_interval: int = 250
    eval_iters: int = 50
    sql_eval_interval: int = 500
    sql_eval_samples: int = 100
    log_interval: int = 25
    checkpoint_steps: tuple = ()  # extra snapshots, e.g. (500,): "what did the model know at step 500?"
    log_layer_grad_norms: bool = False  # per-block gradient norms in log.jsonl (Pre-LN vs Post-LN, E6)
    # start from a trained checkpoint instead of random init (path under artifacts/). If the checkpoint has more
    # K/V heads than this config, its K/V projections are mean-pooled first (MHA -> GQA uptraining, E5)
    init_from: str = ""
    wandb: bool = False
    # M4: pretraining on pre-encoded token shards (doc_format="shards", scripts/encode_pretrain.py)
    train_mix: dict | None = None  # {shard file(s) joined by "+": weight}, see training/shards.py
    val_shards: dict | None = None  # {name: shard file}: one val loss each, e.g. {"val": ..., "val_sql": ...}
    checkpoint_minutes: float = 0  # also save last.pt (with optimizer) every N minutes: Kaggle sessions end
    resume: bool = False  # continue from checkpoints/last.pt if it exists
    sample_every: int = 0  # steps between greedy samples of sample_prompts (samples/<step>.txt)
    sample_prompts: tuple = ()
    compile: bool = False  # torch.compile the model
    session_hours: float = 0  # save last.pt and stop after this long (Kaggle sessions end at 12 h); resume later
    stop_at_step: int = 0  # save last.pt and stop after this step (tests; a planned pause)


# ---------------------------------------------------------------------------
# config
# ---------------------------------------------------------------------------
def load_config(path: str, overrides: list[str] = ()) -> tuple[TrainConfig, GPTConfig]:
    """Config files are plain Python: every top-level name is a TrainConfig or GPTConfig field.
    run_name defaults to the config path, e.g. configs/pretrain/gpt2_sql.py -> pretrain/gpt2_sql."""
    raw = {k: v for k, v in runpy.run_path(path).items() if not k.startswith("_")}
    raw.setdefault("run_name", str(Path(path).resolve().relative_to(ROOT / "configs").with_suffix("")))
    for o in overrides:  # --key=value
        k, v = o.lstrip("-").split("=", 1)
        try:
            raw[k] = eval(v, {}, {})  # numbers, tuples, True/False
        except Exception:
            raw[k] = v
    tnames = {f.name for f in fields(TrainConfig)}
    mnames = {f.name for f in fields(GPTConfig)}
    unknown = set(raw) - tnames - mnames
    if unknown:
        raise SystemExit(f"unknown config keys: {sorted(unknown)}")
    tcfg = TrainConfig(**{k: v for k, v in raw.items() if k in tnames})
    mcfg = GPTConfig(**{k: v for k, v in raw.items() if k in mnames})
    return tcfg, mcfg


def pick_device(name: str) -> str:
    if name != "auto":
        return name
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def git_commit() -> str:
    if os.environ.get("NANOSQL_COMMIT"):  # set by kaggle/run.py (no .git on Kaggle)
        return os.environ["NANOSQL_COMMIT"]
    try:
        sha = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, stderr=subprocess.DEVNULL)
        dirty = subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT).strip()
        return sha.decode().strip() + ("-dirty" if dirty else "")
    except Exception:
        return "no-commit"


# ---------------------------------------------------------------------------
# data: tokenize once, cache as uint16 .bin, sample random windows
# ---------------------------------------------------------------------------
def tokenize_file(path: Path, tok: BPETokenizer, doc_format: str, tok_path: Path) -> np.ndarray:
    cache = path.with_name(f"{path.stem}.{tok_path.stem}.bin")
    if cache.exists() and cache.stat().st_mtime > max(path.stat().st_mtime, tok_path.stat().st_mtime):
        return np.memmap(cache, dtype=np.uint16, mode="r")
    print(f"tokenizing {path} -> {cache.name}")
    t0 = time.time()
    ids: list[int] = []
    if doc_format in ("lines", "docs"):
        text = path.read_text()
        docs = text.splitlines() if doc_format == "lines" else text.split("\n\n")
        for doc in docs:
            if doc.strip():
                ids.append(tok.eot_id)  # every document starts after an eot: matches how we sample
                ids.extend(tok.encode(doc.strip()))
        ids.append(tok.eot_id)
    else:
        ids = tok.encode(path.read_text())
    assert tok.vocab_size < 2**16
    arr = np.array(ids, dtype=np.uint16)
    arr.tofile(cache)
    print(f"  {len(arr):,} tokens in {time.time() - t0:.0f}s")
    return arr


class Batcher:
    def __init__(self, data: np.ndarray, block_size: int, batch_size: int, device: str):
        assert len(data) > block_size + 1, "dataset shorter than block_size"
        self.data, self.T, self.B, self.device = data, block_size, batch_size, device

    def get(self):
        ix = torch.randint(len(self.data) - self.T - 1, (self.B,))
        x = torch.stack([torch.from_numpy(self.data[i : i + self.T].astype(np.int64)) for i in ix])
        y = torch.stack([torch.from_numpy(self.data[i + 1 : i + 1 + self.T].astype(np.int64)) for i in ix])
        if self.device == "cuda":
            return x.pin_memory().to(self.device, non_blocking=True), y.pin_memory().to(self.device, non_blocking=True)
        return x.to(self.device), y.to(self.device)


# ---------------------------------------------------------------------------
# optimisation
# ---------------------------------------------------------------------------
def lr_at(step: int, c: TrainConfig) -> float:
    """Linear warmup, then cosine decay to min_lr (Phase 3 will study this properly)."""
    if step < c.warmup_steps:
        return c.lr * (step + 1) / c.warmup_steps
    if step >= c.max_steps:
        return c.min_lr
    progress = (step - c.warmup_steps) / max(1, c.max_steps - c.warmup_steps)
    return c.min_lr + 0.5 * (1 + math.cos(math.pi * progress)) * (c.lr - c.min_lr)


def make_optimizer(model: torch.nn.Module, c: TrainConfig, device: str):
    # weight decay on matrices only; not on biases, LayerNorm gains (or anything 1-D)
    params = [p for p in model.parameters() if p.requires_grad]
    decay = [p for p in params if p.dim() >= 2]
    no_decay = [p for p in params if p.dim() < 2]
    groups = [{"params": decay, "weight_decay": c.weight_decay}, {"params": no_decay, "weight_decay": 0.0}]
    return torch.optim.AdamW(groups, lr=c.lr, betas=tuple(c.betas), fused=device == "cuda")


@torch.no_grad()
def estimate_loss(model, batchers: dict, iters: int, ctx) -> dict:
    model.eval()
    out = {}
    for split, b in batchers.items():
        losses = torch.zeros(iters)
        for k in range(iters):
            x, y = b.get()
            with ctx:
                _, loss = model(x, y)
            losses[k] = loss.item()
        out[split] = losses.mean().item()
    model.train()
    return out


# ---------------------------------------------------------------------------
# checkpoints
# ---------------------------------------------------------------------------
def save_checkpoint(path: Path, model, opt, mcfg, tcfg, step, best_val, extra: dict | None = None):
    """opt=None saves weights only (snapshots: 3x smaller, enough for eval). Written to a temp file first, then
    renamed: a session killed mid-save leaves the previous checkpoint intact."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save({"model": model.state_dict(), "optimizer": opt.state_dict() if opt else None, "model_cfg": asdict(mcfg),
                "train_cfg": asdict(tcfg), "step": step, "best_val": best_val, "commit": git_commit(),
                **(extra or {})}, tmp)
    tmp.replace(path)


def init_weights_from(model: GPT, path: Path) -> None:
    from nanosql.model.attention import mha_to_gqa

    ck = torch.load(path, map_location="cpu", weights_only=False)
    sd, src = ck["model"], GPTConfig(**ck["model_cfg"])
    if src.n_kv_head != model.cfg.n_kv_head:
        print(f"init_from {path.name}: pooling K/V heads {src.n_kv_head} -> {model.cfg.n_kv_head}")
        sd = mha_to_gqa(sd, src.n_head, model.cfg.n_kv_head) if src.n_kv_head == src.n_head else sd
    model.load_state_dict(sd)


def load_checkpoint(path, device: str = "auto"):
    """-> (model, tokenizer, model_cfg, device). Used by eval/."""
    device = pick_device(device)
    ck = torch.load(path, map_location=device, weights_only=False)
    mcfg = GPTConfig(**ck["model_cfg"])
    model = GPT(mcfg).to(device)
    model.load_state_dict(ck["model"])
    model.eval()
    tok = BPETokenizer.load(artifact(ck["train_cfg"]["tokenizer_path"]))
    return model, tok, mcfg, device


# ---------------------------------------------------------------------------
# main loop
# ---------------------------------------------------------------------------
def train(tcfg: TrainConfig, mcfg: GPTConfig):
    seed_everything(tcfg.seed)
    device = pick_device(tcfg.device)
    tok_path = artifact(tcfg.tokenizer_path)
    tok = BPETokenizer.load(tok_path)
    mcfg.vocab_size = tok.vocab_size

    if tcfg.doc_format == "shards":
        from nanosql.training.shards import MixBatcher, find_shard_dir

        shard_dir = find_shard_dir()
        print(f"shards: {shard_dir}")
        # the shards are raw ids: they only mean the right words with the tokenizer they were encoded with
        import hashlib
        want = json.loads((shard_dir / "meta.json").read_text()).get("tokenizer_sha256")
        have = hashlib.sha256(tok_path.read_bytes()).hexdigest()[:16]
        assert want in (None, have), f"shards were encoded with tokenizer {want}, but {tok_path.name} is {have}"
        batchers = {"train": MixBatcher(tcfg.train_mix, shard_dir, mcfg.block_size, tcfg.batch_size, device,
                                        tcfg.seed)}
        for k, (name, f) in enumerate(tcfg.val_shards.items()):
            if f.endswith(".txt"):  # plain text under artifacts/, one doc per line: encode it once
                from nanosql.training.shards import encode_lines
                f = str(encode_lines(artifact(f), tok_path, RUNS_DIR / tcfg.run_name / f"{name}.bin"))
            batchers[name] = MixBatcher({f: 1.0}, shard_dir, mcfg.block_size, tcfg.batch_size, device, 10_000 + k)
        train_data = np.zeros(sum(batchers["train"].tokens()), dtype=np.uint8)  # sizes only, for the report
        val_data = np.zeros(sum(batchers[n].tokens()[0] for n in tcfg.val_shards), dtype=np.uint8)
    elif tcfg.doc_format == "nl2sql":
        from nanosql.training.examples import ExampleBatcher, tokenize_examples

        train_data = tokenize_examples(artifact(tcfg.train_path), tok, tok_path)
        val_data = tokenize_examples(artifact(tcfg.val_path), tok, tok_path)
        batchers = {split: ExampleBatcher(d, mcfg.block_size, tcfg.batch_size, device, tok.eot_id, tcfg.mask_prompt)
                    for split, d in (("train", train_data), ("val", val_data))}
        train_data, val_data = train_data[0], val_data[0]  # token arrays, for the size report below
    else:
        train_data = tokenize_file(artifact(tcfg.train_path), tok, tcfg.doc_format, tok_path)
        val_data = tokenize_file(artifact(tcfg.val_path), tok, tcfg.doc_format, tok_path)
        batchers = {
            "train": Batcher(train_data, mcfg.block_size, tcfg.batch_size, device),
            "val": Batcher(val_data, mcfg.block_size, tcfg.batch_size, device),
        }

    model = GPT(mcfg).to(device)
    if device == "cuda" and mcfg.use_sdpa:
        print(f"SDPA backends enabled: flash {torch.backends.cuda.flash_sdp_enabled()} | mem-efficient "
              f"{torch.backends.cuda.mem_efficient_sdp_enabled()} | math {torch.backends.cuda.math_sdp_enabled()} | "
              f"GPU compute capability {torch.cuda.get_device_capability()} (flash needs >= 8.0)")
    if tcfg.init_from:
        init_weights_from(model, artifact(tcfg.init_from))
    opt = make_optimizer(model, tcfg, device)

    # mixed precision: bf16 on Ampere+, fp16 + GradScaler on T4 (no fast bf16), fp32 on mps/cpu
    if device == "cuda":
        # T4 (compute 7.5) reports bf16 as "supported" but only emulates it (slow): use native bf16 only on Ampere+
        dtype = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
        ctx = torch.autocast("cuda", dtype=dtype)
    else:
        dtype, ctx = torch.float32, nullcontext()
    scaler = torch.amp.GradScaler("cuda", enabled=dtype == torch.float16)

    exp_dir = RUNS_DIR / tcfg.run_name
    ck_dir = exp_dir / "checkpoints"
    (exp_dir / "samples").mkdir(parents=True, exist_ok=True)
    meta = {"train": asdict(tcfg), "model": asdict(mcfg), "device": device, "dtype": str(dtype),
            "commit": git_commit(), "n_params": model.num_params(),
            "train_tokens": int(len(train_data)), "val_tokens": int(len(val_data))}
    (exp_dir / "config.json").write_text(json.dumps(meta, indent=2))
    start_step, best_val = 0, float("inf")
    if tcfg.resume and (ck_dir / "last.pt").exists():
        ck = torch.load(ck_dir / "last.pt", map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        if ck.get("scaler"):
            scaler.load_state_dict(ck["scaler"])
        if ck.get("batcher") and hasattr(batchers["train"], "set_state"):
            batchers["train"].set_state(ck["batcher"])
        if ck.get("torch_rng") is not None:
            torch.set_rng_state(ck["torch_rng"])
        start_step, best_val = ck["step"] + 1, ck["best_val"]
        print(f"resumed from {ck_dir / 'last.pt'} at step {start_step} (best val {best_val:.4f})")
    log_f = open(exp_dir / "log.jsonl", "a" if start_step else "w")

    def log(rec):
        log_f.write(json.dumps(rec) + "\n")
        log_f.flush()

    wb = None
    if tcfg.wandb:
        import wandb
        wb = wandb.init(project="nanoSQL", name=tcfg.run_name, config=meta)

    sql_eval = None
    if tcfg.sql_eval_interval and tcfg.sql_eval_samples:
        from nanosql.evaluation.sql_validity import connect_readonly, evaluate, load_train_set, sample_queries
        con, train_set = connect_readonly(), load_train_set(artifact(tcfg.train_path))

        def sql_eval(step):
            samples = sample_queries(model, tok, tcfg.sql_eval_samples, device, max_new_tokens=min(128, mcfg.block_size - 1))
            model.train()
            m = evaluate(samples, con, train_set)
            (exp_dir / "samples" / f"{step:06d}.txt").write_text("\n".join(samples) + "\n")
            return m

    def save_last(step):
        """Everything needed to continue exactly: weights, optimizer moments, loss scale, data sampler, RNG."""
        save_checkpoint(ck_dir / "last.pt", raw_model, opt, mcfg, tcfg, step, best_val,
                        extra={"scaler": scaler.state_dict(), "torch_rng": torch.get_rng_state(),
                               "batcher": batchers["train"].state() if hasattr(batchers["train"], "state") else None})

    def write_samples(step):
        model.eval()
        lines = []
        for p in tcfg.sample_prompts:
            x = torch.tensor([[tok.eot_id] + tok.encode(p)], device=device)
            out = raw_model.generate(x, 40, temperature=0)[0, x.size(1):].tolist()
            lines.append(f"{p}|{tok.decode(out[: out.index(tok.eot_id)] if tok.eot_id in out else out)}")
        model.train()
        (exp_dir / "samples" / f"{step:06d}.txt").write_text("\n".join(lines) + "\n")
        print(f"step {step:5d} | samples: " + " || ".join(lines))

    raw_model = model  # generate() and checkpoints use the plain module; training may use a compiled wrapper
    if tcfg.compile:
        model = torch.compile(model)
    last_save = session_start = time.time()
    tokens_per_step = tcfg.batch_size * tcfg.grad_accum * mcfg.block_size
    print(f"device {device} ({dtype}) | {model.num_params() / 1e6:.2f}M params | "
          f"{len(train_data) / 1e6:.2f}M train tokens | {tokens_per_step:,} tokens/step | "
          f"~{tcfg.max_steps * tokens_per_step / len(train_data):.1f} epochs")

    model.train()
    t0 = time.time()
    for step in range(start_step, tcfg.max_steps + 1):
        last = step == tcfg.max_steps

        if step % tcfg.eval_interval == 0 or last:
            losses = estimate_loss(model, batchers, tcfg.eval_iters, ctx)
            rec = {"step": step, "train_loss": losses["train"], "val_loss": losses["val"],
                   **{f"{k}_loss": v for k, v in losses.items() if k not in ("train", "val")}}
            print(f"step {step:5d} | eval " + " ".join(f"{k} {v:.4f}" for k, v in losses.items()))
            if losses["val"] < best_val:
                best_val = losses["val"]
                if step > 0:
                    save_checkpoint(ck_dir / "best.pt", raw_model, None if tcfg.checkpoint_minutes else opt, mcfg,
                                    tcfg, step, best_val)
            log(rec)
            if wb:
                wb.log(rec, step=step)

        if step in tcfg.checkpoint_steps:
            save_checkpoint(ck_dir / f"step_{step:06d}.pt", raw_model, None, mcfg, tcfg, step, best_val)
        if tcfg.sample_every and tcfg.sample_prompts and (step % tcfg.sample_every == 0 or last):
            write_samples(step)

        if sql_eval and (step % tcfg.sql_eval_interval == 0 or last):
            m = sql_eval(step)
            rec = {"step": step, "valid_sql": m["valid_rate"], "nonempty": m["nonempty_rate"],
                   "unique": m["unique_rate"], "memorized": m["memorized_rate"], "novel_valid": m["novel_valid_rate"],
                   **{f"level{k}": v for k, v in m["levels"].items()},
                   **{f"invalid_level{k}": v for k, v in m["invalid_levels"].items()}}
            print(f"step {step:5d} | valid SQL {100 * m['valid_rate']:.0f}% | novel+valid {100 * m['novel_valid_rate']:.0f}% "
                  f"| unique {100 * m['unique_rate']:.0f}%")
            log(rec)
            if wb:
                wb.log(rec, step=step)

        if last:
            break

        lr = lr_at(step, tcfg)
        for g in opt.param_groups:
            g["lr"] = lr
        for _ in range(tcfg.grad_accum):
            x, y = batchers["train"].get()
            with ctx:
                _, loss = model(x, y)
            scaler.scale(loss / tcfg.grad_accum).backward()
        scaler.unscale_(opt)
        layer_norms = None
        if tcfg.log_layer_grad_norms and step % tcfg.log_interval == 0:  # before clipping: the raw gradient
            layer_norms = [torch.norm(torch.stack([p.grad.norm() for p in b.parameters() if p.grad is not None])).item()
                           for b in model.blocks]
        gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), tcfg.grad_clip)
        scaler.step(opt)
        scaler.update()
        opt.zero_grad(set_to_none=True)

        out_of_time = tcfg.session_hours and time.time() - session_start > 3600 * tcfg.session_hours
        if out_of_time or step == tcfg.stop_at_step > 0:
            save_last(step)
            print(f"step {step:5d} | paused: saved last.pt; run again with resume=True to continue")
            log_f.close()
            return best_val
        if tcfg.checkpoint_minutes and time.time() - last_save > 60 * tcfg.checkpoint_minutes:
            save_last(step)
            last_save = time.time()
            print(f"step {step:5d} | saved last.pt")

        if step % tcfg.log_interval == 0:
            if device == "cuda":
                torch.cuda.synchronize()  # GPU work is async: wait for it, or the timing measures nothing
            dt = time.time() - t0
            t0 = time.time()
            tps = tokens_per_step * (tcfg.log_interval if step > start_step else 1) / dt
            rec = {"step": step, "loss": loss.item(), "lr": lr, "grad_norm": gnorm.item(), "tok_per_s": tps}
            if device == "cuda":
                rec["peak_mem_mb"] = torch.cuda.max_memory_allocated() / 2**20
            if layer_norms is not None:
                rec["layer_grad_norms"] = layer_norms
            print(f"step {step:5d} | loss {loss.item():.4f} | lr {lr:.2e} | gnorm {gnorm.item():.2f} | {tps:,.0f} tok/s")
            log(rec)
            if wb:
                wb.log(rec, step=step)

    save_last(tcfg.max_steps)
    log_f.close()
    print(f"done. best val loss {best_val:.4f} | run dir {exp_dir}")
    return best_val
