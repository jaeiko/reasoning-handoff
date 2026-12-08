"""Cut a multiple-choice donor trace only where it commits to the gold option.

choice_context_v2/v3 cut at the first *mention* of the gold option: its text,
"option C", "(C)" or even a bare "C". Donors read every option aloud before
deciding, so the cut usually fell while the donor was still evaluating the
options (MMLU-Pro, 12/8 audit: 708 cuts, 5 at an actual selection; mean cut at
45% of the trace versus 79% for the first selection).

choice_selection_v1 cuts only at a sentence that selects or endorses the gold
option, and cuts at the start of that sentence so the receiver never sees the
commitment. A trace with no such sentence is kept whole. Mentions, comparisons
and rejections ("C is not correct") are not exposure.
"""
from __future__ import annotations

import re

POLICY = "choice_selection_v1"

_REF = r"(?:(?:option|choice|answer)\s+)?(?:\*\*)?\(?{label}\)?(?:\*\*)?"
_GOOD = (r"(?:the\s+)?(?:(?:most\s+)?(?:correct|right|best|accurate|appropriate|likely|valid|true)"
         r"(?:\s+(?:answer|option|choice|one|statement))?|answer)")
_NEG = re.compile(r"\b(?:not|n't|never|no\s+longer|incorrect|wrong|unlikely|false)\b", re.I)
_HEDGE = re.compile(r"\b(?:if|whether|unless|suppose|assuming|maybe|might|could|or\s+is)\b", re.I)


def _label_patterns(label):
    ref = _REF.format(label=re.escape(label))
    # "A or C" is still undecided, so a label joined to another label is not a selection.
    lab = r"(?<![\w'’])" + ref + r"(?![\w'’])(?!\s*(?:or|and|/)\s*(?:option\s+)?\(?[A-Z]\b)"
    return (
        ("answer_tag", r"<answer>\s*\(?" + re.escape(label) + r"\)?(?![\w])"),
        ("boxed", r"\\boxed\s*\{\s*(?:\\(?:text|mathrm)\s*\{\s*)?\(?" + re.escape(label) + r"\)?\s*\}"),
        ("answer_is", r"\b(?:final\s+|correct\s+|right\s+|best\s+)?(?:answer|option|choice)\s*"
                      r"(?:is|would\s+be|should\s+be|must\s+be|has\s+to\s+be|seems\s+to\s+be|"
                      r"appears\s+to\s+be|=|:)\s*(?:\*\*)?\s*" + lab),
        ("choose", r"\b(?:choose|select|pick|go\s+with|going\s+with|opt\s+for|settle\s+on|"
                   r"answer\s+with|mark)\s+" + lab),
        ("label_is_good", lab + r"(?:\s*\([^()\n]{0,120}\))?\s*(?:is|seems|looks|appears|must\s+be|"
                                r"should\s+be|would\s+be)\s+(?:to\s+be\s+)?(?:like\s+)?" + _GOOD + r"\b"),
        ("label_fits", lab + r"\s+(?:fits|matches|works|is\s+it|it\s+is)\b"),
        ("so_label", r"(?:^|[.!:;\n]\s*|\b(?:so|thus|therefore|hence)\b,?\s+)(?:the\s+answer\s+is\s+)?"
                     + lab + r"\s*(?:[.!]|$)"),
        ("thats_label", r"\b(?:so|thus|therefore|hence)\s*,?\s+(?:it(?:'|’)?s|it\s+is|that(?:'|’)?s|"
                        r"that\s+is|the\s+answer\s+is|answer)\s*:?\s+" + lab + r"(?![\w])"),
    )


def _text_patterns(value):
    words = value.strip().split()
    if not words:
        return ()
    text = r"(?<!\w)[\"“']?" + r"\s+".join(map(re.escape, words)) + r"[\"”']?(?!\w)"
    return (
        ("answer_is_text", r"\b(?:final\s+|correct\s+|right\s+|best\s+)?answer\s*"
                           r"(?:is|would\s+be|should\s+be|must\s+be|=|:)\s*" + text),
        ("text_is_good", text + r"\s*(?:is|seems|looks|appears)\s+(?:to\s+be\s+)?" + _GOOD + r"\b"),
    )


def options(question):
    return dict(re.findall(r"(?m)^\(([A-Z]|\d{1,2})\)[ \t]+(.+)$", question))


def sentence_start(text, index):
    """Start of the sentence containing index (after ., !, ? followed by space, or a newline)."""
    best = 0
    for match in re.finditer(r"(?:[.!?](?:\*\*)?[\"”')\]]*\s+|\n+)", text[:index]):
        best = match.end()
    return best


def _sentence(text, index):
    start = sentence_start(text, index)
    tail = re.search(r"[.!?](?=\s|$)|\n", text[index:])
    end = index + tail.end() if tail else len(text)
    return start, text[start:end]


def selections(text, gold, question=""):
    """Every gold commitment in text with its sentence span. Labels are upper case."""
    gold = str(gold).strip().strip("()")
    found = []
    patterns = list(_label_patterns(gold))
    value = options(question).get(gold)
    if value:
        patterns += list(_text_patterns(value))
    for name, expression in patterns:
        flags = re.I if name.endswith("_text") or name == "text_is_good" else 0
        # Keywords are case-insensitive; decide() then requires the label in upper case
        # so the article "a" never reads as option A.
        compiled = re.compile(expression if flags else _ci_keywords(expression), flags | re.M)
        for match in compiled.finditer(text):
            start, sentence = _sentence(text, match.start())
            local = match.start() - start
            before = sentence[:local]
            span = sentence[local:local + (match.end() - match.start()) + 40]
            if name not in ("answer_tag", "boxed"):
                if _NEG.search(span[: match.end() - match.start() + 15]) or _NEG.search(before[-25:]):
                    continue
                if _HEDGE.search(before) or sentence.rstrip().endswith("?"):
                    continue
            found.append(dict(pattern=name, start_char=match.start(), end_char=match.end(),
                              sentence_start=start, strength="selection"))
    return sorted(found, key=lambda e: (e["sentence_start"], e["start_char"]))


def _ci_keywords(expression):
    """Fold case for the whole pattern; _label_is_upper re-checks the label afterwards."""
    return r"(?i:" + expression + r")"


def decide(text, gold, question=""):
    gold = str(gold).strip().strip("()")
    marks = [m for m in selections(text, gold, question) if _label_is_upper(text, m, gold)]
    if not marks:
        return dict(screen_policy=POLICY, action="keep", cut_char=None, evidence=[])
    return dict(screen_policy=POLICY, action="cut", cut_char=marks[0]["sentence_start"], evidence=marks)


def _label_is_upper(text, mark, gold):
    if mark["pattern"] in ("answer_is_text", "text_is_good") or not gold.isalpha():
        return True
    window = text[mark["start_char"]:mark["end_char"]]
    return re.search(r"(?<![A-Za-z])" + re.escape(gold.upper()) + r"(?![A-Za-z])", window) is not None
