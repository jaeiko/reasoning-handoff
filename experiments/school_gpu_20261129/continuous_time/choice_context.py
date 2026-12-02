"""Disambiguate bare choice letters using the donor text alone, before receiver scoring."""
import re

POLICY = "choice_context_v3"
PRONOUN = re.compile(
    r"\bI(?=\s+(?:need|think|recall|know|remember|can|should|must|have|am|"
    r"wonder|want|guess|believe|will|would|did|do|understand|might|see|get|found|"
    r"calculated|got|read|was|could|compute|calculate|count|assume|substitute)\b"
    r"|['’](?:m|ll|ve|d)\b)"
)
CHOICE_RANGE = re.compile(
    r"(?i:\b(?:options|choices|labels|alternatives)\s+(?:(?:are|range|run|go|labeled|labelled)\s+)?"
    r"(?:from\s+)?)\(?([A-Z])\)?\s*(?:through|to|[-–—])\s*\(?([A-Z])\)?\b"
)
VARIABLES = re.compile(r"(?i:\b(?:variables|registers)\s+)([A-Z](?:,\s*[A-Z])+(?:,?\s+and\s+[A-Z])?)\b")
PRODUCT = re.compile(r"\b[A-Z]\b(?:[ \t]*(?:\*|×|·|\\times\b|multiplied by)[ \t]*\b[A-Z]\b)+")
ION_EQUATION = re.compile(r"(?:⇌|⇄|<=>|\\rightleftharpoons)\s*H(?:\^?\+|⁺)\s*\+\s*([A-Z])(?:\^?-|⁻|−)")


def refine(text, decision):
    if decision.get("screen_policy") != "choice_context_v2":
        return decision
    # A stronger overlapping mark, e.g. 'answer is I', is retained independently.
    contexts = {match.span(): "first_person_pronoun" for match in PRONOUN.finditer(text)}
    for match in CHOICE_RANGE.finditer(text):
        if match[1] < match[2]:
            for group in (1, 2):
                contexts[match.span(group)] = "range_of_choice_labels"
    for match in VARIABLES.finditer(text):
        for token in re.finditer(r"\b[A-Z]\b", match[1]):
            start = match.start(1) + token.start()
            contexts[start, start + 1] = "declared_variable_list"
    for match in PRODUCT.finditer(text):
        for token in re.finditer(r"\b[A-Z]\b", match[0]):
            start = match.start() + token.start()
            contexts[start, start + 1] = "factor_in_product"
    for match in ION_EQUATION.finditer(text):
        contexts[match.span(1)] = "ion_in_equation"
    eligible = []
    marks = []
    for original in decision["evidence"]:
        mark = dict(original)
        if mark.get("context") in {"selection", "unreviewed_mention"}:
            span = (mark["start_char"], mark["end_char"])
            context = contexts.get(span)
            if context and mark["pattern"] == "standalone_option_label":
                mark["context"] = context
            else:
                eligible.append(span[0])
        marks.append(mark)
    return dict(decision, evidence=marks, screen_policy=POLICY,
                cut_char=min(eligible) if eligible else None, action="cut" if eligible else "keep")
