"""A short, model-written intermediate result, captured during one generation."""
from __future__ import annotations

from .core import validate_text


EVIDENCE_OPEN = "<evidence>"
EVIDENCE_CLOSE = "</evidence>"
EVIDENCE_TOKENS = 64


def donor_question(item):
    return (
        item["question"] + "\n\n"
        "Begin analyzing the problem. As soon as you derive one concrete fact, rule, or relation "
        "that a second solver can use, write it inside <evidence> and </evidence> in your thinking. "
        "Write one or two short sentences, at most 32 words. State what you have established "
        "and, if needed, what remains to check. Use the details of this problem. "
        "Keep the choice undecided in the evidence block. Do not include the final answer, "
        "its option label or wording, or a list eliminating every other option. "
        "If generation continues after </evidence>, continue working normally."
    )


def evidence_packet(trace, tokenizer):
    """Extract the exact text from a single closed block, never a new summary."""
    if trace.count(EVIDENCE_OPEN) != 1 or trace.count(EVIDENCE_CLOSE) != 1:
        return None
    start = trace.index(EVIDENCE_OPEN) + len(EVIDENCE_OPEN)
    end = trace.index(EVIDENCE_CLOSE)
    if end <= start or trace[end + len(EVIDENCE_CLOSE):].strip():
        return None
    raw = trace[start:end]
    text = raw.strip()
    if not text:
        return None
    if any(tag in text.casefold() for tag in ("<answer>", "</answer>")):
        return None
    try:
        validate_text(text)
    except ValueError:
        return None
    tokens = len(tokenizer.encode(text, add_special_tokens=False))
    if not 0 < tokens <= EVIDENCE_TOKENS:
        return None
    start += len(raw) - len(raw.lstrip())
    return {"text": text, "start_char": start, "end_char": start + len(text),
            "provider_retokenized_tokens": tokens}
