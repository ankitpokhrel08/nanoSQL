"""The question -> SQL prompt every Qwen model in this project is trained and served with (M3.5 on).

Kept free of torch so the hosted app (llama.cpp, no torch) builds exactly the same prompt as training did.
"""


def prompt_text(schema: str, question: str, shots: list[dict] = ()) -> str:
    """Schema once, then optional solved examples, then the open question."""
    parts = [f"### Schema\n{schema}\n"]
    for s in shots:
        parts.append(f"### Question\n{s['question']}\n### SQL\n{s['sql']}\n")
    parts.append(f"### Question\n{question}\n### SQL\n")
    return "\n".join(parts)
