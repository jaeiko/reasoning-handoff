"""Prospective stopping on an AIME relation and a usable next operation.

No gold answer or receiver prediction is available to the stopping predicate.
A symbolic operation is a measurable proxy; its mathematical value requires review.
"""

import ast
import math
import re

from .core import validate_text
from .stage_domains import EXPLICIT
from .stage_stop import OPERATORS


PROTOCOL = "aime_relation_next_v1"
OPEN = "<relation>"
FIRST = "</relation>"
NEXT = "</next>"
READY = "aime_first_actionable_v1"
STOPS = {"fixed": None, "relation": FIRST, "ready": READY}
MATH_CALLS = {
    "abs", "arccos", "arcsin", "arctan", "binom", "binomial", "ceil", "choose", "comb",
    "cos", "count", "det", "exp", "factorial", "floor", "gcd", "lcm", "ln", "log",
    "log10", "max", "min", "mod", "perm", "product", "product_over", "sin", "sqrt",
    "sum", "sum_over", "tan",
}
RESULT_NAMES = {"target", "result", "answer"}
ACTION = re.compile(
    r"\b(?:add|subtract|multipl(?:y|ies)|divide|sum|count|enumerate|factor|substitute|"
    r"eliminate|expand|intersect|differentiate|integrate|equate|square|reduce|"
    r"maximize|minimize|compare|combine|partition|rearrange|invert|isolate|"
    r"apply (?:the )?(?:quadratic formula|chinese remainder theorem|binomial theorem|"
    r"pigeonhole principle|law of (?:sines|cosines)|pythagorean theorem))\b", re.I
)
TERMS = re.compile(r"[A-Za-z][A-Za-z_0-9]*")
FILLER = {"a", "an", "the", "and", "or", "of", "to", "get", "find", "solve", "for",
          "using", "with", "by", "then", "it", "this", "that", "value", "target", "result",
          "answer", "equation", "relation", "quantity"}
ANSWER_VALUE = re.compile(
    r"\b(?:answer|target|result)\s*(?:=|is|:)\s*[-+]?(?:\d+(?:\.\d+)?|zero|one|two|three|"
    r"four|five|six|seven|eight|nine|ten|eleven|twelve|\w+teen|\w+ty)(?=\s*(?:[.,;!<\n]|$))", re.I
)
NUMERIC_EXPRESSION = r"[-+0-9*/%(). \t^]+"
NUMERIC_RESULT = re.compile(
    r"\b(?:answer|target|result)\s*(?:=|is|:)\s*" + NUMERIC_EXPRESSION
    + r"(?=\s*(?:<|[;\n]|$))", re.I
)


def donor_prompt(item):
    schema = item["stage_schema"]
    if item["dataset"] != "aime2025" or schema["mode"] != "math":
        raise ValueError("This stopping rule is specified for the fixed AIME math inputs")
    view = schema["view"]
    validate_text(view)
    return view + (
        "\n\nGive another solver an unfinished mathematical hint. A bracketed input is hidden. "
        "In the open <relation> write one useful symbolic equation. Use ASCII names, * for "
        "multiplication, and ** for powers. Give descriptive names to the quantities in the "
        "equation. Do not put prose in the equation. Close </relation>. "
        "Then write <next>one instruction for the next calculation</next>. Name the operation "
        "and what it acts on; repeat at least one variable name from the equation. If the equation "
        "already gives a method, state how to apply it to the problem. Give a specific step, not "
        "just 'solve the equation'. Write the instruction in words without numbers. Stop there. "
        "Do not substitute hidden values, finish the calculation, or give the numerical answer."
    )


def unsafe(text):
    return bool("<|" in text or "\ufffd" in text or EXPLICIT.search(text)
                or ANSWER_VALUE.search(text) or NUMERIC_RESULT.search(text))


def equation(text):
    """Return variable names from a symbolic equality, excluding function and result names."""
    line = text.strip().replace("^", "**").replace("×", "*").replace("÷", "/").replace("−", "-")
    if len(line) > 240 or line.count("=") != 1 or "\n" in line or unsafe(line):
        return set()
    try:
        lhs, rhs = (ast.parse(side.strip(), mode="eval").body for side in line.split("="))
    except (SyntaxError, ValueError, RecursionError):
        return set()
    names, funcs = set(), set()
    for expr in (lhs, rhs):
        for node in ast.walk(expr):
            if isinstance(node, ast.Call):
                if (not isinstance(node.func, ast.Name) or node.func.id not in MATH_CALLS
                        or not node.args or node.keywords):
                    return set()
                funcs.add(node.func.id)
            elif isinstance(node, ast.Name):
                if not re.fullmatch(r"[A-Za-z][A-Za-z_0-9]*", node.id):
                    return set()
                names.add(node.id)
            elif isinstance(node, ast.Constant):
                if (type(node.value) not in (int, float)
                        or (isinstance(node.value, float) and not math.isfinite(node.value))):
                    return set()
            elif not isinstance(node, (ast.Load, ast.BinOp, ast.UnaryOp, *OPERATORS)):
                return set()
    operands = names - funcs - RESULT_NAMES - {"pi"}
    rhs_names = {n.id for n in ast.walk(rhs) if isinstance(n, ast.Name)} - funcs
    if isinstance(lhs, ast.Name) and (not rhs_names or lhs.id in RESULT_NAMES & rhs_names):
        return set()
    if ast.dump(lhs) == ast.dump(rhs):
        return set()
    return operands


def next_operation(text, operands):
    words = [w.lower() for w in TERMS.findall(text)]
    action = ACTION.search(text)
    if (not 4 <= len(words) <= 45 or not action or unsafe(text)
            or re.search(r"[\d=<>]", text) or not set(words) & {v.lower() for v in operands}):
        return False
    return len(set(words) - FILLER - set(action.group().lower().split())) >= 2


def read_blocks(text):
    # Some generations repeat the prefilled opener. It is markup, never part of the hint.
    text = text.lstrip().removeprefix(OPEN)
    value, end, rest = text.partition(FIRST)
    if not end:
        return "", "", "first_relation_missing"
    value = value.strip()
    if unsafe(value):
        return "", "", "answer_or_invalid_output"
    names = equation(value)
    if not names:
        return "", "", "invalid_first_relation"
    rest = rest.lstrip()
    if not rest.startswith("<next>"):
        return value, "", "next_operation_missing"
    step, end, _ = rest[len("<next>"):].partition(NEXT)
    if not end:
        return value, "", "next_operation_missing"
    step = step.strip()
    if not next_operation(step, names):
        return value, "", "invalid_next_operation"
    return value, value + "\n" + step, "operation_after_relation"


def stop_seen(text, rule):
    if rule == READY:
        return bool(read_blocks(text)[1])
    return bool(rule and rule in text)


def packet(text, cut, _item, stopped):
    if cut not in STOPS:
        raise ValueError("Unknown AIME stopping condition")
    if not text.strip() or unsafe(text):
        return "", "answer_or_invalid_output"
    if cut == "fixed":
        clean = re.sub(r"</?(?:relation|next)>", "\n", text)
        before, start, fragment = clean.rpartition("<")
        if start and any(tag.startswith("<" + fragment) for tag in (OPEN, FIRST, "<next>", NEXT)):
            clean = before
        clean = clean.strip()
        if re.fullmatch(NUMERIC_EXPRESSION, clean):
            return "", "answer_or_invalid_output"
        return (clean, "fixed_prefix") if clean else ("", "empty_fixed_prefix")
    first, full, reason = read_blocks(text)
    if not stopped:
        return "", reason if not full else "no_verified_stop"
    if cut == "relation":
        return (first, "accepted_first_relation") if first else ("", reason)
    return full, reason
