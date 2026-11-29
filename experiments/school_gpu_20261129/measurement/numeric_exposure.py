"""Locate signed number literals and subtraction operands in generated text."""

import re
from decimal import Decimal, InvalidOperation


NUMBER_BODY = r"(?:(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|\.\d+)(?:[Ee][+-]?\d+)?"
SIGN_SPACING = r"(?:[^\S\r\n]|\\[,;:! ])"
MAGNITUDE = re.compile(NUMBER_BODY)
LITERAL = re.compile(
    rf"(?:(?P<sign>[+−-]){SIGN_SPACING}*|(?<![\w.]))(?P<number>{NUMBER_BODY})(?!\w|\.\d)"
)
TEX_SPACING = frozenset(",;:! ")
GREEK_VARIABLES = frozenset("""
    alpha beta gamma delta epsilon varepsilon zeta eta theta vartheta iota kappa lambda
    mu nu xi omicron pi varpi rho varrho sigma varsigma tau upsilon phi varphi chi psi omega
""".split())


def follows_operand(text, end):
    """Look left on the same line to distinguish subtraction from a unary sign."""
    while end:
        if end >= 2 and text[end - 2] == "\\" and text[end - 1] in TEX_SPACING:
            end -= 2
        elif text[end - 1].isspace() and text[end - 1] not in "\r\n":
            end -= 1
        else:
            break
    if not end:
        return False
    if text[end - 1].isdigit() or text[end - 1] in ")]}":
        return True
    if not text[end - 1].isalpha():
        return False
    start = end - 1
    while start and (text[start - 1].isalnum() or text[start - 1] == "_"):
        start -= 1
    if start and text[start - 1] == "\\":
        return text[start:end].lower() in GREEK_VARIABLES
    if end - start == 1:
        return True
    # A named variable in an explicitly written expression, e.g. x = total - 117.
    left = start
    while left and text[left - 1] in " \t":
        left -= 1
    return bool(left and text[left - 1] in "$=(+*/^")


def number_literals(text):
    """Yield the exact input span and numeric value in the order they appear."""
    for match in LITERAL.finditer(text):
        if match["sign"] and follows_operand(text, match.start()):
            match = MAGNITUDE.match(text, match.start("number"))
        try:
            raw = re.sub(SIGN_SPACING, "", match.group()).replace(",", "").replace("−", "-")
            value = Decimal(raw)
        except InvalidOperation:
            continue
        yield match, value


def matching_literals(text, gold):
    try:
        expected = Decimal(str(gold).replace(",", "").replace("−", "-"))
    except InvalidOperation:
        return
    for match, value in number_literals(text):
        if value == expected:
            yield match
