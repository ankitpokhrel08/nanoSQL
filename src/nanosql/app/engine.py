"""Question -> SQL -> rows for any SQLite database, on a laptop (M6).

    eng = Engine(adapter="artifacts/models/m5_B/adapter")          # base model + our LoRA, loaded once
    ans = eng.ask(con, "How many dogs are owned by female students?", vote=8)
    ans.sql, ans.result.rows, ans.candidates

The prompt is the M5 training prompt (schema with foreign keys + question), so any adapter from
scripts/anyschema.py works here unchanged. vote=N samples N more answers and keeps the one whose *result* most
candidates agree on (errors are dropped), which also replaces an answer that doesn't run.
"""

import time
from dataclasses import dataclass, field

from nanosql.app.db import Result, run_query, schema_of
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
    def __init__(self, model: str = qwen.DEFAULT_MODEL, adapter: str | None = None, device: str = "auto"):
        self.device = pick_device(device)
        self.model, self.tok = qwen.load(model, self.device)
        if adapter:
            from peft import PeftModel

            # merge the LoRA into the weights: same answers, faster generation (no extra adapter matmuls)
            self.model = PeftModel.from_pretrained(self.model, adapter).merge_and_unload().eval()
        self._schemas = {}

    def schema(self, con) -> str:
        if id(con) not in self._schemas:
            self._schemas[id(con)] = schema_of(con, keys=True)
        return self._schemas[id(con)]

    def ask(self, con, question: str, vote: int = 0) -> Answer:
        t0 = time.time()
        prompt = qwen.prompt_text(self.schema(con), question)
        sql = qwen.generate(self.model, self.tok, [prompt], self.device, batch_size=1)[0]
        cands = [sql]
        if vote:
            cands += qwen.sample(self.model, self.tok, [prompt], self.device, n=vote, batch_size=1)[0]
            run = lambda c, s: (lambda r: (r.ok, r.rows))(run_query(c, s, timeout_s=2.0))
            sql = vote_by_result(con, cands, run=run)
        return Answer(sql, run_query(con, sql), cands, time.time() - t0)
