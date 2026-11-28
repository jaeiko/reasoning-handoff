"""Post-generation arithmetic observations and atomic CSV reports."""

import ast
import csv
import operator
import re

OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Mod: operator.mod,
    ast.FloorDiv: operator.floordiv,
}
LITERAL = re.compile(r"(?<![\w.])\d+(?:,\d{3})*(?!\w|\.\d|,\d)")


def arithmetic(node):
    if isinstance(node, ast.Constant) and type(node.value) is int and abs(node.value) < 10**18:
        return node.value
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        value = arithmetic(node.operand)
        return -value if isinstance(node.op, ast.USub) else value
    if isinstance(node, ast.BinOp) and type(node.op) in OPERATORS:
        value = OPERATORS[type(node.op)](arithmetic(node.left), arithmetic(node.right))
        if abs(value) < 10**24:
            return value
    raise ValueError("unsupported expression")


def csv_write(path, rows):
    if not rows:
        return
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)


# Restricted to complete, standalone integer equalities to avoid claiming errors for subexpressions.
EQUALITY = re.compile(
    r"^\s*[\x24]?\s*([0-9+*/%(), \t−–×÷-]{1,150})\s*=\s*(−?-?\d[\d,]*)\s*[\x24.]?\s*$"
)


def arithmetic_disagreements(text):
    errors = []
    for line in (text or "").splitlines():
        match = EQUALITY.fullmatch(line)
        if not match:
            continue
        expr = (
            match[1].strip().replace("−", "-").replace("–", "-").replace("×", "*").replace(",", "")
        )
        # Plain / and division requiring rounding are intentionally outside this exact integer check.
        if not re.search(r"[+*%/-]", expr):
            continue
        try:
            node = ast.parse(expr, mode="eval").body
            if not isinstance(node, ast.BinOp):
                continue
            value = arithmetic(node)
            written = int(match[2].replace("−", "-").replace(",", ""))
        except (SyntaxError, ValueError, ZeroDivisionError, RecursionError):
            continue
        if written != value:
            errors.append(dict(printed=line.strip(), calculated=value, written=written))
    return errors
