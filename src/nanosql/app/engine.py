"""Question -> SQL -> rows for SQLite, Postgres or MySQL, on a laptop (M6).

    eng = Engine(adapter="artifacts/runs/anyschema/coder15_rl/adapter")      # LoRA + its base model, loaded once
    db = open_db("pets.sqlite")                                             # or postgresql://..., mysql://...
    ans = eng.ask(db, "How many dogs are owned by female students?", vote=8)
    ans.sql (as run, in the database's dialect), ans.result.rows, ans.candidates (as the model wrote them)

The prompt is the M5 training prompt (schema with foreign keys + question), so any adapter from
scripts/anyschema.py works here unchanged. vote=N samples N more answers and keeps the one whose *result* most
candidates agree on (errors are dropped), which also replaces an answer that doesn't run.
"""

import json
import time
from dataclasses import dataclass, field

from pathlib import Path

from nanosql.app.db import Database, Result
from nanosql.evaluation.nl2sql_eval import vote as vote_by_result
from nanosql.pretrained import qwen
from nanosql.training.pretrain import pick_device


@dataclass
class Answer:
    sql: str
    result: Result
    candidates: list[str] = field(default_factory=list)
    seconds: float = 0.0


class Engine:
    def __init__(self, model: str | None = None, adapter: str | None = None, device: str = "auto"):
        """model=None: the base the adapter was trained on (adapter_config.json), else qwen.DEFAULT_MODEL."""
        self.device = pick_device(device)
        if model is None:
            cfg = Path(adapter) / "adapter_config.json" if adapter else None
            model = json.loads(cfg.read_text())["base_model_name_or_path"] if cfg and cfg.exists() else qwen.DEFAULT_MODEL
        self.model_name = model
        self.model, self.tok = qwen.load(model, self.device, half=self.device in ("cuda", "mps"))
        if adapter:
            from peft import PeftModel

            # merge the LoRA into the weights: same answers, faster generation (no extra adapter matmuls)
            self.model = PeftModel.from_pretrained(self.model, adapter).merge_and_unload().eval()
        # prompt format the adapter was trained with (written by anyschema.py train; older adapters: keys only)
        fmt = Path(adapter) / "prompt.json" if adapter else None
        self.prompt = json.loads(fmt.read_text()) if fmt and fmt.exists() else {"keys": True, "values": False}

    def ask(self, db: Database, question: str, vote: int = 0) -> Answer:
        """The model writes SQLite-style SQL; db.run translates it to the database's dialect, guards and runs it."""
        t0 = time.time()
        prompt = qwen.prompt_text(db.schema(keys=True, values=self.prompt.get("values", False)), question)
        sql = qwen.generate(self.model, self.tok, [prompt], self.device, batch_size=1)[0]
        cands = [sql]
        if vote:
            cands += qwen.sample(self.model, self.tok, [prompt], self.device, n=vote, batch_size=1)[0]
            run = lambda d, s: (lambda r: (r.ok, r.rows))(d.run(s, timeout_s=2.0))
            sql = vote_by_result(db, cands, run=run)
        res = db.run(sql)
        return Answer(res.sql or sql, res, cands, time.time() - t0)
