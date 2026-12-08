"""Ten numbered reasoning steps: the donor instruction and the step boundaries.

STEP_REQUEST and the marker rules are copied unchanged from
experiments/school_gpu_20261129/boundaries.py (branch experiment/school-gpu-measurement-v7),
so a step found here is the step the school GPU's live run would have found.
The school run calls the receiver while the donor is still generating; here the
donor's whole output is saved first and the same check is replayed token by token.
"""
import re

STEP_REQUEST = (
    "\n\nInside your reasoning, solve this problem in exactly ten substantive, numbered steps. "
    "Write each step only when doing the actual work, not as a list of planned topics. "
    "Start each step on a new line with 'Step N:' and finish its work on a new line with "
    "'[END STEP N]', using the actual number from 1 to 10 in both places. "
    "Then proceed to the next step. Give your final answer after finishing the reasoning. "
    "Keep the final answer or option label out of the numbered steps."
)
OPEN = re.compile(r'(?im)^[ \t]*(?:\*\*)?step[ \t]+(10|[1-9])[ \t]*:(?:\*\*)?[ \t]*')
END = re.compile(r'(?im)^[ \t]*\[end[ \t]+step[ \t]+(10|[1-9])\][ \t]*(?=\r?\n|$)')
STEPS = tuple(range(1, 11))

# Why a donor has no cut at a given step (every later step shares the reason).
MISSING_REASONS = (
    "source_trace_empty",            # thinking opened and closed with nothing inside
    "source_trace_invalid",          # no usable thinking block (missing/unexpected tags)
    "malformed_or_out_of_order_step_marker",
    "model_context_limit_before_step",  # the token cap ended thinking first
    "donor_closed_before_requested_step",
)


class StepBoundaries:
    """Accept one newly completed, nonempty step before reading any subsequent text."""

    def __init__(self):
        self.previous = 0
        self.completed = 0
        self.errors = []

    def check(self, text):
        fresh = text[self.previous:]
        ends = list(END.finditer(fresh))
        if not ends:
            return None
        latest = ends[-1]
        if fresh[latest.end():].strip():
            return None
        start, end = self.previous, self.previous + latest.end()
        seq = int(latest[1])
        opens = list(OPEN.finditer(fresh[:latest.start()]))
        valid = (len(ends) == 1 and len(opens) == 1 and int(opens[0][1]) == seq
                 and seq == self.completed + 1)
        body = fresh[opens[0].end():latest.start()].strip() if len(opens) == 1 else ''
        if not valid or not re.search(r'[\w\d]', body):
            event = (seq, start, end)
            if event not in self.errors:
                self.errors.append(event)
            return None
        self.previous, self.completed = end, seq
        return seq


def step_cuts(trace_ids, tokenizer):
    """Replay the live check over saved thinking tokens.

    As in the live run, the check runs only after a token whose text contains ']'.
    Returns ({step: {"ids", "text", "token_count"}}, detector errors).
    """
    detector = StepBoundaries()
    cuts = {}
    for index, token in enumerate(trace_ids):
        if ']' not in tokenizer.decode([token], skip_special_tokens=False):
            continue
        ids = list(trace_ids[: index + 1])
        text = tokenizer.decode(ids, skip_special_tokens=False)
        step = detector.check(text)
        if step is None:
            continue
        cuts[step] = {"ids": ids, "text": text, "token_count": len(ids)}
        if step == STEPS[-1]:
            break
    return cuts, [list(e) for e in detector.errors]


def missing_reason(trace_status, errors):
    """The reason shared by every step after the last completed one."""
    if trace_status == "empty":
        return "source_trace_empty"
    if trace_status not in ("complete", "partial"):
        return "source_trace_invalid"
    if errors:
        return "malformed_or_out_of_order_step_marker"
    if trace_status == "partial":
        return "model_context_limit_before_step"
    return "donor_closed_before_requested_step"


def ends_at_step(text, step):
    """The cut ends exactly with the step's closing marker (trailing whitespace allowed)."""
    ends = list(END.finditer(text))
    return bool(ends) and int(ends[-1][1]) == step and not text[ends[-1].end():].strip()
