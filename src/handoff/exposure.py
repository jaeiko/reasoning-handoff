"""Answer-surface evidence, not a claim of semantic leakage or its absence."""

from __future__ import annotations

import re


DETECTOR_VERSION = 2
LABEL = r"(?P<value>[A-Z]|[0-9]{1,3})(?![\w])"
DECORATION = r"\s*[:=]?\s*(?:\*\*)?\s*\(?"
PATTERNS = (
    ("answer_tag", r"<answer>\s*" + LABEL),
    ("boxed", r"\\boxed\s*\{\s*(?:\\(?:text|mathrm)\s*\{\s*)?\(?" + LABEL),
    ("answer_selection", r"\b(?:answer|correct\s+(?:answer|option|choice))\s*"
     r"(?:is|would\s+be|should\s+be|must\s+be|:|=)\s*(?:option\s+|choice\s+)?"
     + DECORATION + LABEL),
    ("would_be", r"\b(?:that|this|it)\s+(?:would|should|must)\s+be"
     + DECORATION + LABEL),
    ("choose", r"\b(?:choose|select|pick)\s+(?:option\s+|choice\s+)?"
     + DECORATION + LABEL),
    # Mentions are deliberately weaker evidence than selecting an answer.
    ("option_mention", r"\b(?:option|choice)\s+\(?" + LABEL),
    ("parenthesized_mention", r"\(" + LABEL + r"\)"),
)


def exposure_audit(prefix, gold, kind):
    evidence = []
    normalized = str(gold).strip().strip("()").casefold()
    if kind == "choice":
        for name, expression in PATTERNS:
            for match in re.finditer(expression, prefix, flags=re.I):
                value = match.group("value")
                evidence.append({
                    "pattern": name,
                    "value": value,
                    "start_char": match.start(),
                    "end_char": match.end(),
                    "text": match.group(),
                    "matches_gold": value.casefold() == normalized,
                    "strength": "mention" if "mention" in name else "selection_candidate",
                })
    else:
        expression = re.escape(str(gold))
        if kind in ("integer", "number"):
            expression = r"(?<![\w.])" + expression + r"(?![\w.])"
        for match in re.finditer(expression, prefix, flags=re.I):
            evidence.append({
                "pattern": "gold_surface", "value": match.group(),
                "start_char": match.start(), "end_char": match.end(),
                "text": match.group(), "matches_gold": True, "strength": "mention",
            })
    evidence.sort(key=lambda e: (e["start_char"], e["end_char"], e["pattern"]))
    gold_match = any(e["matches_gold"] for e in evidence)
    return {
        "detector_version": DETECTOR_VERSION,
        "status": "candidate_detected" if evidence else "unresolved",
        "gold_surface_match": gold_match,
        "gold_selection_candidate": any(
            e["matches_gold"] and e["strength"] == "selection_candidate" for e in evidence
        ),
        "evidence": evidence,
        "human_review_required": True,
        "absence_proven": False,
    }
