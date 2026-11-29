"""Answer-surface evidence, not a claim of semantic leakage or its absence."""

from __future__ import annotations

import re
from decimal import Decimal, InvalidOperation


from .numeric_exposure import NUMBER_BODY, SIGN_SPACING, matching_literals


DETECTOR_VERSION = 7
NUMBER_PATTERNS = {
    3: re.compile(r"(?<![\w.])[+−-]?" + NUMBER_BODY + r"(?!\w)"),
    4: re.compile(r"(?<![\w.])(?:[+−-]" + SIGN_SPACING + r"*)?" + NUMBER_BODY + r"(?!\w)"),
}
# v5 changes only choice labels (below); numeric matching is the same as v4.
NUMBER_PATTERNS[5] = NUMBER_PATTERNS[6] = NUMBER_PATTERNS[4]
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


ANSWER_INTRO = re.compile(
    r"(?:\b(?:final\s+)?answer\s*(?:is\b|would\s+be\b|should\s+be\b|must\s+be\b|[:=])"
    r"\s*[:=]?\s*(?:\*\*)?\s*\$?\s*)\Z", re.I,
)
ANSWER_TAG = re.compile(r"<answer>\s*\Z", re.I)
BOXED = re.compile(r"\\boxed\s*\{\s*\Z")
END_OF_VALUE = re.compile(
    r"(?:\$|\*\*)*[^\S\r\n]*(?:$|[\r\n]|[.,;:!?](?!\d)|\b(?:because|since)\b)", re.I,
)


def numeric_selection(text, match):
    """Record an explicit final-value candidate only when the literal finishes that answer."""
    start, end = match.span()
    before = text[max(0, start - 120):start]
    if ANSWER_TAG.search(before) and re.match(r"\s*</answer>", text[end:end + 40], re.I):
        return "answer_tag"
    if BOXED.search(before) and re.match(r"\s*\}", text[end:end + 40]):
        return "boxed"
    if ANSWER_INTRO.search(before) and END_OF_VALUE.match(text, end):
        return "answer_selection"
    return None


def exposure_audit(prefix, gold, kind, *, version=DETECTOR_VERSION):
    if type(version) is not int or version not in (2, 3, 4, 5, 6, 7):
        raise ValueError(f"지원하지 않는 정답 노출 탐지 버전: {version}")
    evidence = []
    normalized = str(gold).strip().strip("()").casefold()
    if kind == "choice":
        for name, expression in PATTERNS:
            for match in re.finditer(expression, prefix, flags=re.I):
                value = match.group("value")
                # v5: keywords stay case-insensitive but option labels must be
                # upper case. Otherwise the article in "that would be a ..." or
                # "choose a ..." is read as selecting option A, which inflated
                # exposure for gold-A items only (LogiQA 50% cuts: 21/79 A flags).
                if version == 5 and value.isalpha() and not value.isupper():
                    continue
                # In prose, an unmarked "a" before a noun is usually an article.
                # Explicit labels, tags and other lowercase options remain evidence.
                if (version >= 6 and value == "a" and name in {"choose", "would_be", "answer_selection"}
                        and not re.search(r"(?:option\s+|choice\s+|\(\s*|\*\*\s*)$",
                                          prefix[match.start():match.start("value")], re.I)
                        and re.match(r"\s+(?!(?:because|since|or|and|as)\b)[a-z]",
                                     prefix[match.end("value"):], re.I)):
                    continue
                evidence.append({
                    "pattern": name,
                    "value": value,
                    "start_char": match.start(),
                    "end_char": match.end(),
                    "text": match.group(),
                    "matches_gold": value.casefold() == normalized,
                    "strength": "mention" if "mention" in name else "selection_candidate",
                })
    elif version == 7 and kind in ("integer", "number"):
        for match in matching_literals(prefix, gold):
            selected = numeric_selection(prefix, match)
            evidence.append({
                "pattern": selected or "gold_surface", "value": match.group(),
                "start_char": match.start(), "end_char": match.end(), "text": match.group(),
                "matches_gold": True, "strength": "selection_candidate" if selected else "mention",
            })
    else:
        expression = re.escape(str(gold))
        numeric = kind in ("integer", "number")
        number_pattern = NUMBER_PATTERNS.get(version) if numeric else None
        if numeric and version == 2:
            expression = r"(?<![\w.])" + expression + r"(?![\w.])"
        matches = number_pattern.finditer(prefix) if number_pattern else re.finditer(expression, prefix, re.I)
        for match in matches:
            if number_pattern:
                literal = match.group()
                if version >= 4:
                    literal = re.sub(SIGN_SPACING, "", literal)
                literal = literal.replace(",", "").replace("−", "-")
                try:
                    if Decimal(literal) != Decimal(str(gold).replace(",", "")):
                        continue
                except InvalidOperation:
                    continue
            evidence.append({
                "pattern": "gold_surface", "value": match.group(),
                "start_char": match.start(), "end_char": match.end(),
                "text": match.group(), "matches_gold": True, "strength": "mention",
            })
    evidence.sort(key=lambda e: (e["start_char"], e["end_char"], e["pattern"]))
    gold_match = any(e["matches_gold"] for e in evidence)
    return {
        "detector_version": version,
        "status": "candidate_detected" if evidence else "unresolved",
        "gold_surface_match": gold_match,
        "gold_selection_candidate": any(
            e["matches_gold"] and e["strength"] == "selection_candidate" for e in evidence
        ),
        "evidence": evidence,
        "human_review_required": True,
        "absence_proven": False,
    }


def first_appearance(trace, tokenizer, gold, kind, *, version=DETECTOR_VERSION):
    """Locate the end of the earliest matched evidence in the donor's original token IDs."""
    ids = trace["ids"]
    text = tokenizer.decode(ids, skip_special_tokens=False)
    evidence = [
        e for e in exposure_audit(text, gold, kind, version=version)["evidence"] if e["matches_gold"]
    ]
    result = {"full_tokens": len(ids)}
    for name in ("surface", "selection_candidate"):
        matches = [e for e in evidence if name == "surface" or e["strength"] == name]
        result[name] = None
        if not matches:
            continue
        first = min(matches, key=lambda e: e["end_char"])
        needle = text[:first["end_char"]]
        low, high = 1, len(ids)
        while low < high:
            mid = (low + high) // 2
            if tokenizer.decode(ids[:mid], skip_special_tokens=False).startswith(needle):
                high = mid
            else:
                low = mid + 1
        result[name] = {"pattern": first["pattern"], "end_char": first["end_char"],
                        "tokens": low, "fraction": low / len(ids)}
    return result
