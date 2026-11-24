"""Prospective plan- and relation-boundaries for quantitative MMLU-Pro items."""
from __future__ import annotations

import ast
import math
import re

from .core import validate_text


OPEN = "<plan>"
STOPS = {"plan": "</plan>", "relation": "</relation>", "fixed": None}
FUNCTIONS = {"sqrt", "log", "ln", "log10", "exp", "sin", "cos", "tan", "asin", "abs",
             "comb", "factorial", "normal_cdf", "normal_ppf", "min", "max"}
CONSTANTS = {"pi", "e", "g"}
OPERATORS = (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow, ast.Mod, ast.UAdd, ast.USub)
PLAN_ACTION = re.compile(r"\b(?:compar|calculat|relat|combin|express|convert|scal|appl|comput|find|"
                         r"evaluat|deriv|estimat|subtract|multipl|divid|determin|equat|integrat|"
                         r"sum|count|normaliz|adjust|form|solv|tak|identif|obtain|use|us[ei]ng|"
                         r"connect|add|associat|model|represent|set|establish|link)\w*\b", re.I)


def donor_prompt(item):
    if item.get("dataset", "mmlupro") != "mmlupro":
        from .stage_domains import donor_prompt as domain_prompt
        return domain_prompt(item)
    stem, choices, _ = item["question"].partition("\n(A) ")
    schema = item["stage_schema"]
    names = schema["variables"]
    if not choices or not names or len(names) != len(set(names)) or any(
        not re.fullmatch(r"[a-z][a-z_]*", n) or n in FUNCTIONS | CONSTANTS | {"result"} for n in names
    ):
        raise ValueError("Invalid stage item or variable names")
    raw = schema["hidden_value"]
    number = r"(?<!\d)(?<!\d[.,])" + re.escape(raw) + r"(?!\d|[.,]\d)"
    if not re.search(r"\d", raw) or len(re.findall(number, stem)) != 1:
        raise ValueError(f"Hidden quantity must occur exactly once in {item['id']}")
    # A unit in the selector disambiguates repeated numbers; hide only its value.
    marker = re.sub(r"[\d.,]+", "[" + names[0] + "]", raw, count=1)
    masked = re.sub(number, lambda _: marker, stem)
    return (
        masked + "\n\nWrite a hint for another solver. The bracketed quantity and the choices "
        "are withheld. Use these variable names: " + ", ".join(names) + ".\n"
        "In the open <plan> block, write one short sentence saying what to do with at least two "
        "of the listed variable names. Use the exact names. "
        "Use words only; do not calculate, write an equation, or choose an answer. Close </plan>. "
        "Immediately write <relation>result = expression</relation>, using the listed variables "
        "symbolically, before substituting values. Use ordinary arithmetic, ** for powers, or a "
        "named math function. Do not guess the hidden value or give a final answer. "
        "If you continue after the formula, check the method using words."
    )


def formula_valid(text, variables):
    match = re.fullmatch(r"\s*result\s*=\s*([^=<>\n]{1,200})\s*", text)
    if not match:
        return False
    expression = match[1].strip().replace("^", "**").replace("×", "*").replace("÷", "/")
    try:
        root = ast.parse(expression, mode="eval")
    except (SyntaxError, ValueError, RecursionError):
        return False
    used = set()
    called = {n.func for n in ast.walk(root) if isinstance(n, ast.Call)}
    for node in ast.walk(root):
        if isinstance(node, ast.Call):
            if (not isinstance(node.func, ast.Name) or node.func.id not in FUNCTIONS or node.keywords
                    or not node.args):
                return False
        elif isinstance(node, ast.Name):
            if node.id not in set(variables) | CONSTANTS and node not in called:
                return False
            used.add(node.id)
        elif isinstance(node, ast.Constant):
            if type(node.value) not in (float, int) or not math.isfinite(node.value):
                return False
        elif not isinstance(node, (ast.Expression, ast.Load, ast.BinOp, ast.UnaryOp, *OPERATORS)):
            return False
    return set(variables).issubset(used) and any(isinstance(n, (ast.BinOp, ast.Call)) for n in ast.walk(root))


def packet(text, boundary, variables, stopped):
    """Return exact readable content in all arms. Labels and parser checks use no gold."""
    if not text.strip() or "\ufffd" in text or re.search(r"</?answer\b|<\|", text, re.I):
        return "", "empty_or_invalid_output"
    if boundary == "fixed":
        joined = re.sub(r"</plan>\s*<relation>", "\n", text)
        cleaned = re.sub(r"</?(?:plan|relation)>", "", joined).strip()
        return (cleaned, "fixed_prefix") if cleaned else ("", "empty_fixed_prefix")
    if not stopped:
        return "", "no_completed_marker"
    pattern = r"\s*([^<>]+?)\s*</plan>"
    if boundary == "relation":
        pattern += r"\s*<relation>\s*([^<>]+?)\s*</relation>"
    match = re.fullmatch(pattern + r"\s*", text, re.S)
    if not match:
        return "", "invalid_block_order_or_trailing_text"
    plan = match[1].strip()
    if (not 3 <= len(plan.split()) <= 40 or re.search(r"[\d=]|\boption\s+[A-J]\b", plan, re.I)
            or not re.search(r"[a-zA-Z]", plan)):
        return "", "plan_contains_formula_answer_or_invalid_length"
    named = sum(bool(re.search(r"(?<!\w)" + re.escape(n).replace("_", "[_ -]") + r"(?!\w)",
                              plan, re.I)) for n in variables)
    if named < min(2, len(variables)) or not PLAN_ACTION.search(plan):
        return "", "plan_missing_action_or_named_inputs"
    if boundary == "relation" and not formula_valid(match[2].strip(), variables):
        return "", "incomplete_or_unrecognized_relation"
    result = plan if boundary == "plan" else plan + "\n" + match[2].strip()
    validate_text(result)
    return result, "accepted"
