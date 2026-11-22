"""A short, model-written intermediate result, captured during one generation."""
from __future__ import annotations

from .core import validate_text


EVIDENCE_OPEN = "<evidence>"
EVIDENCE_CLOSE = "</evidence>"
EVIDENCE_TOKENS = 64


def donor_question(item):
    return (
        item["question"] + "\n\n"
        "Continue the open <evidence> block now. In one or two short sentences, at most "
        "32 words, give a specific derived fact or relationship a second solver can use. "
        "Apply it to the details of this problem. If useful, state what still needs checking. "
        "Close the block with </evidence> immediately after writing the note. "
        "Do not first work through the answer choices. Leave the final answer, its option "
        "label and wording, and eliminations that decide the answer out of the note. "
        "If generation continues after </evidence>, continue working normally."
    )


def evidence_packet(trace, tokenizer):
    """Extract only generated text after an opening tag supplied in the prompt."""
    if EVIDENCE_OPEN in trace or trace.count(EVIDENCE_CLOSE) != 1:
        return None
    end = trace.index(EVIDENCE_CLOSE)
    if trace[end + len(EVIDENCE_CLOSE):].strip():
        return None
    raw = trace[:end]
    text = raw.strip()
    if not text or "\ufffd" in text:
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
    start = len(raw) - len(raw.lstrip())
    return {"text": text, "start_char": start, "end_char": start + len(text),
            "provider_retokenized_tokens": tokens}
