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


def first_statement(text: str) -> str:
    """The first SQL statement in free-form output, on one line. Our fine-tuned models answer on one line, but an
    untrained model writes SQL the way people do: over several lines, sometimes in a ``` fence, then an explanation.
    Keep everything up to the first ';', blank line or '###' heading, drop fences and -- comments, join the lines."""
    lines = []
    for raw in text.strip().split("\n"):
        line = raw.strip()
        if line.startswith("```") or line.startswith("--"):
            continue
        if not line or line.startswith("###"):
            if lines:
                break
            continue
        lines.append(line)
        if ";" in line:
            break
    return " ".join(lines).split(";")[0].strip()
