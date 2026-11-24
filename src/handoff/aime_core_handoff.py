"""Stop a live AIME derivation at the provider's pre-answer readiness checkpoint."""

import re

from .core import validate_text


PROTOCOL = "aime_pre_answer_core_v1"
CONTEXT = "context"
MARKER = "[[HANDOFF_READY]]"
STOPS = {"core_handoff": MARKER}
CHECKPOINT = re.compile(r"(?:^|\n)[ \t]{0,8}" + re.escape(MARKER))
OPEN = (
    "I should derive the decisive intermediate results. Once the remaining work is only "
    "routine arithmetic, I should mark that point before evaluating the requested answer."
)
ANSWER_START = re.compile(
    r"\\boxed\s{0,8}\{|<answer>|"
    r"\b(?:final |numerical |requested )?answer\s{0,8}"
    r"(?:is\s{1,8}|equals\s{1,8}|[:=]\s{0,8})"
    r"(?:\$?[+-]?[0-9]|\b(?:zero|one|two|three|four|five|six|seven|eight|nine|ten|"
    r"eleven|twelve|[a-z]{1,8}teen|[a-z]{1,8}ty|hundred)\b)",
    re.I,
)
INTEGER_SURFACE = re.compile(r"(?<![\w.])[0-9]{1,3}(?!\w|\.[0-9])")


def donor_prompt(item):
    if item["dataset"] != "aime2025" or item["kind"] != "integer":
        raise ValueError("This handoff is for AIME integer-answer problems")
    question = item["question"]
    validate_text(question)
    return question + (
        "\n\nDevelop the mathematical reasoning in your normal notation. Derive the decisive "
        "intermediate results, constraints, and any case counts a second model needs. A first "
        "equation or an instruction to calculate is not enough if a substantive derivation "
        "remains. As soon as all necessary results are available and only the mechanical "
        "combination or evaluation remains, write " + MARKER + " on a new line in your reasoning. "
        "Name the remaining operation but do not evaluate it or state the requested final "
        "integer. Keep reasoning until that point, and place the marker before the answer."
    )


def stop_offset(text):
    """First complete checkpoint or answer cue in the generated text."""
    marker = CHECKPOINT.search(text)
    answer = ANSWER_START.search(text)
    if answer and (not marker or answer.start() < marker.start()):
        return answer.end()
    return marker.end() if marker else None


def packet(text, cut, item, stopped):
    if cut not in STOPS:
        raise ValueError("Unknown AIME content stopping condition")
    marker = CHECKPOINT.search(text)
    prefix = text[:marker.start()] if marker else text
    if ANSWER_START.search(prefix):
        return "", "answer_cue_before_checkpoint"
    if not (marker and stopped):
        return "", "checkpoint_missing"
    prefix = prefix.strip()
    if not prefix or "\ufffd" in prefix:
        return "", "empty_or_invalid_hint"
    validate_text(prefix)
    # Gold is used only to keep an already stopped candidate out of the receiver input.
    # The live stopping criterion and the donor prompt are independent of it.
    gold = int(item["answer"])
    if any(int(number) == gold for number in INTEGER_SURFACE.findall(prefix)):
        return "", "gold_number_in_candidate"
    return prefix, "accepted_pre_answer_checkpoint"
