"""Verify a concrete pre-answer calculation at live reasoning boundaries."""

import ast
import math
import operator
import re
import time
from bisect import bisect_right
from decimal import Decimal, DecimalException, localcontext

from .core import digest, validate_text


PROTOCOL = "verified_pre_answer_v1"
METHOD = "verified_handoff"
STOPS = {METHOD: None}
OPEN = ""
ACCEPTED = "accepted_verified_pre_answer"
FIRST_PAIRS = 5
DATASETS = {"aime2025": 30, "mmlupro": 24, "supergpqa": 24}
OPTION = re.compile(r"(?m)^\(([A-Z])\)[ \t]+(.+)$")
OPTION_REFERENCE = re.compile(r"\banswer\s+(?:choices?|options?)\b|\b(?:choice|option)\s+\(?(?-i:[A-Z])\b", re.I)
DECIMAL_SURFACE = re.compile(
    r"(?<![\w.])[+−-]?(?:(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|\.\d+)"
    r"(?:[eE][+-]?\d{1,4})?(?!\w|\.\d)",
)
LITERAL_FRACTION = re.compile(
    r"\\(?:d?frac|tfrac)\s*\{([+-]?\d+)\}\s*\{(\d+)\}"
    r"|(?<![\w.])[+-]?\d+\s*/\s*\d+(?!\w|\.\d)",
)
CHOICE_CUE = re.compile(
    r"\b(?:answer|correct\s+(?:option|choice))\s*(?:is|would be|should be|must be|:|=)"
    r"\s*(?:option\s+|choice\s+)?\*{0,2}\(?(?-i:([A-Z]))\)?\*{0,2}(?=\s*[.!?;\n])", re.I,
)
EXPLICIT_CHOICE = re.compile(
    r"\b(?:choose|select|pick|(?:this|that|it)\s+(?:would|should|must)\s+be)\s+"
    r"(?:option|choice)\s+\*{0,2}\(?(?-i:([A-Z]))\)?\*{0,2}(?=\s*[.!?;\n]|$)", re.I,
)
CHOICE_SENTENCE = re.compile(
    r"(?:^|[.!?\n])\s*(?:(?:so|thus|therefore|hence|finally)[, ]+)?"
    r"(?:(?:i|we)\s+)?(?:choose|select|pick)\s+\*{0,2}\(?(?-i:([A-Z]))\)?\*{0,2}"
    r"(?=\s*[.!?;\n])", re.I,
)
NUMERIC_ANSWER = re.compile(
    r"\b(?P<explicit>final |numerical |requested )?answer\s*(?:is|equals|[:=])\s*"
    r"(?P<value>\$?[+-]?\d[\d,]*(?:\.\d+)?\$?|zero|one|two|three|four|five|six|seven|"
    r"eight|nine|ten|eleven|twelve|[a-z]+teen|[a-z]+ty)\s*(?=[.!?;\n])",
    re.I,
)
BOUNDARY = re.compile(r"\n|[.!?;,](?=\s|$)|(?<![<>=!])=(?!=)|\\[\])]|\$|\b(?:which equals|equals)\b")
BOUNDARY_CHARS = "\n.!?;,=])$"
REQUEST = re.compile(r"\b(?:find|calculate|determine|compute|what is|how many)\b", re.I)
REQUESTED_EXPRESSION = re.compile(
    r"\s*\$([^$]+)\$(?=\s*(?:[.!?](?:\s+Here\b|\s*$)|$))", re.I,
)
STATEMENT_BREAK = re.compile(r"(?<=[.!?])\s+|\n+")
EXAMPLE_SCOPE = re.compile(r"\b(?:for|in|as) (?:an? |the )?(?:small(?:er)?|toy|illustrative) example\b", re.I)
INTERMEDIATE_ROLE = re.compile(
    r"\b(?P<role>subtotal|summand|(?:partial|intermediate) (?:sum|count|result|value|quantity))"
    r"\s*(?:\b(?:is|was|equals)\b|=)\s*\$?\s*$", re.I,
)
VALUE_ASSERTION = re.compile(
    r"^\s*(?:the\s+)?(?P<quantity>[a-z]+(?:\s+[a-z]+)*)\s+"
    r"(?:\b(?:is|was|equals)\b|=)\s*\$?\s*$", re.I,
)
OPTION_SELECTION_LEAD = re.compile(
    r"\b(?:(?:answer|correct (?:option|choice))\s*(?:is|would be|should be|must be|[:=])"
    r"|choose|select|pick)\s*(?:(?:option|choice)\s+)?$", re.I,
)
OPERAND_BEFORE = re.compile(r"[\w)]\s*[+−*/%^×÷-]\s*\(?\s*\$?\s*$")
OPERAND_AFTER = re.compile(r"^\s*\$?\s*[+−*/%^×÷-]\s*(?:\d|[.(]|[a-z]\b|sqrt\()", re.I)
BOUND_VALUE = re.compile(
    r"\bthe value (?:is|equals) (?P<formula>[^,;]+),\s*where (?P<variable>[a-z])\s*=\s*(?P<binding>.+)$",
    re.I,
)
VALUE_TARGET_CAPTION = re.compile(
    r"\b(?:original|requested|entire) expression\s*(?:is\b|equals\b|=)", re.I,
)
TENTATIVE_STATEMENT = re.compile(
    r"\b(?:let(?: me|['’]s) (?:try|test|guess|assume)|(?:just|only) (?:a|an) (?:guess|assumption)"
    r"|(?:this|that|it) is (?:still )?speculative"
    r"|I (?:still )?can(?:not|['’]t) (?:simplify|determine|derive|compute)\b"
    r"|seems? to (?:be|suggest|imply)|maybe|perhaps)\b", re.I,
)
RESULT_LIST = re.compile(
    r"\b(?P<role>bases|integers|roots|solutions|sizes|values|numbers)(?:\s+[a-z])?"
    r"\s+(?:are|must be|can only be|:)\s*"
    r"(?P<values>[0-9]+(?:\s*(?:,\s*(?:and\s+)?|and\s+)[0-9]+)+)\s*$", re.I,
)
TARGET_WORDS = {
    "sum": r"\b(?:sum|total of)\b",
    "number": r"\b(?:total\s+(?:number|count|solutions|ways|pairs|triples)|ordered (?:pairs|triples)|"
              r"number of ways|number of ordered|total solutions|total count)\b",
    "area": r"\b(?:area|shoelace|determinant)\b",
    "probability": r"\b(?:probability|reduced|numerator|denominator)\b",
    "remainder": r"\b(?:remainder|modulo|mod)\b",
    "difference": r"\b(?:difference|subtract)\b",
    "product": r"\b(?:product|multiply)\b",
    "length": r"\b(?:length|distance)\b",
    "distance": r"\b(?:distance|length)\b",
    "cost": r"\b(?:cost|bill|price|payment|expense)\b",
    "pay": r"\b(?:pay|bill|price|payment|cost)\b",
    "price": r"\b(?:price|payment|cost)\b",
    "mean": r"\b(?:mean|average)\b",
    "average": r"\b(?:mean|average)\b",
    "proportion": r"\b(?:proportion|frequency|2\s*pq)\b",
    "magnification": r"\bmagnification\b",
    "rate": r"\b(?:rate|power|watts?)\b",
    "range": r"\b(?:range|current)\b",
    "deviation": r"\b(?:standard deviation|sigma|σ)\b",
    "reserves": r"\b(?:actual|total)\s+reserves\b",
    "circumradius": r"\b(?:circumradius|radius)\b",
    "speed": r"\b(?:speed|velocity)\b",
    "temperature": r"\b(?:temperature|temp)\b",
    "current": r"\bcurrent\b",
    "voltage": r"\b(?:voltage|potential|emf)\b",
    "resistance": r"\bresistance\b",
    "duration": r"\b(?:duration|elapsed|time)\b",
    "time": r"\b(?:duration|elapsed|time)\b",
    "minimum": r"\b(?:minimum|minimal|smallest|least)\b",
    "maximum": r"\b(?:maximum|maximal|largest|greatest)\b",
    "smallest": r"\b(?:minimum|minimal|smallest|least)\b",
    "largest": r"\b(?:maximum|maximal|largest|greatest)\b",
}
GENERIC_TARGET = r"\b(?:requested|desired|final (?:expression|value|calculation)|answer)\b"
CONSTRAINED_COUNT = re.compile(
    r"\bat (?P<direction>most|least) how many\s+"
    r"(?P<counted>(?:un)?ordered (?:pairs|triples|quadruples))"
    r"[^?]*?\bsuch that\s+[^?]*?\b(?:is|are)\s+(?P<predicate>[a-z]+)\s*\?",
    re.I,
)
COUNTED_ACTION = re.compile(
    r"\bnumber of ways to [a-z]+\s+(?:(?:the|an?|\d+)\s+)*(?P<object>[a-z]+)\b[^.!?]*\bso that\b",
    re.I,
)
COUNTED_OUTCOME = re.compile(
    r"\bnumber of (?:values|integers|cases)\b[^.!?]*\bfor which\b[^.!?]*\b(succeed|fail)s?\s*[.!?]?\s*$",
    re.I,
)
OUTCOME_WORDS = {
    "succeed": r"\b(?:succeed|success)\w*\b",
    "fail": r"\bfail\w*\b",
}
ATTAINED_BOUND = re.compile(
    r"\b(?:upper |lower )?bound (?:is|can be) (?:attained|achieved|realized)"
    r"\s+(?:by|when)\s+[^.!?\n]+"
    r"|[^.!?\n]+\b(?:attains|achieves|realizes) (?:the|this|that) (?:upper |lower )?bound\b",
    re.I,
)
POSITIVE_THRESHOLD = re.compile(
    r"\b(?:smallest|least|minimal)\s+(?:(?:positive\s+)?integer\s+)?(?P<variable>[a-z])\s+"
    r"(?:such that|for which|where)\s+(?P<expression>.+?)\s*(?P<relation>>=?)\s*"
    r"(?P<limit>\d+(?:\.\d+)?)$", re.I,
)
QUANTITY_DECLARATION = re.compile(
    r"\blet\s+(?:(?P<variable>[a-z])\s+(?:be|denote|represent)\s+(?:the\s+)?(?P<role>[a-z][a-z ]*)"
    r"|(?:the\s+)?(?P<alias_role>[a-z][a-z ]*?)\s+be\s+some\s+(?:amount|value),\s+"
    r"let['’]s\s+call\s+it\s+(?P<alias>[a-z]))(?=[,.;:\n])", re.I,
)
CONTINUOUS_TARGET = re.compile(
    r"\b(?:approximate(?:ly)?|estimate|round(?:ed|ing)?|standard deviation|radius|mean|average|"
    r"area|distance|probability|percentage|rate|cost|price|current|power|voltage|resistance|"
    r"velocity|speed|duration)\b", re.I,
)
ARITHMETIC_LEAD = re.compile(
    r"(?:let me|let's|now)\s+(?:do the math|calculate|compute)(?:\s+it)?\W*", re.I,
)
INCOMPLETE_NUMERIC_PUNCTUATION = re.compile(r"\d[.,]$")
FUNCTION = r"(?:abs|sqrt|comb|fact|lcm|gcd|floor|ceil)"
SHAPES = r"triangle|quadrilateral|rectangle|parallelogram|trapezoid|polygon|heptagon|pentagon|hexagon|octagon|circle"
AREA_TARGET = re.compile(rf"\barea\s+of\s+(?:the\s+)?({SHAPES})(?:\s+\$?((?-i:[A-Z]{{2,}}))\b)?", re.I)
NAMED_SHAPE = re.compile(rf"\b({SHAPES})\s+\$?((?-i:[A-Z](?:[-–]?[A-Z]){{2,}}))\b", re.I)
SHOELACE_DIFFERENCE = re.compile(r"\b(sum_?1|s_?1)\s*-\s*(sum_?2|s_?2)\s*=", re.I)
SHOELACE_TERM_SUM = re.compile(
    r"(?im)^\s*(?:so\s+)?(?:the\s+)?(?:total\s+)?(?:shoelace\s+)?sum\s*=\s*"
    r"(?P<terms>term\d+(?:\s*\+\s*term\d+)+)[ \t]*\n\s*=\s*(?P<values>[^\n]+)\Z",
)
HALF_ABSOLUTE = re.compile(r"abs\(.+\)\s*/\s*2|1\s*/\s*2\s*\*\s*abs\(.+\)")
ANNOTATED_AMOUNT = re.compile(r"(?<=\d)\s+\((?:required|excess|initial|extra|additional)\)", re.I)
PRICE_RATE_PRODUCT = re.compile(
    r"(?P<quantity>\d+(?:\.\d+)?)\s*(?P<unit>kWh|Wh|hours?|miles?|km)\b\s*\*\s*"
    r"(?P<rate>\d+(?:\.\d+)?)\s*(?P<currency>cents?|dollars?)\s*(?:/|per\s+)\s*(?P=unit)\b",
    re.I,
)
NUMERIC_TAIL = re.compile(
    rf"(?<!\w)((?:{FUNCTION}|[0-9(+\-])(?:{FUNCTION}|[0-9+*/%().,\-\s]|[eE](?=[+-]?\d))*)$"
)
OPERATORS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.Mod: operator.mod,
}
SUPERSCRIPTS = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹", "0123456789")


def donor_prompt(item):
    if item["dataset"] not in DATASETS or item["kind"] not in ("integer", "choice"):
        raise ValueError("The live verifier is for the fixed calculation cohorts")
    question = item["question"]
    validate_text(question)
    option_rule = (
        " Leave the last calculation before mapping the result to the listed options, "
        "and do not state a selected label or the answer choice text."
        if item["kind"] == "choice" else ""
    )
    return question + (
        "\n\nDevelop a mathematical derivation that another solver can finish. "
        "Write the reasoning in short steps and make the derived intermediate values and "
        "all relevant cases explicit. State the final expression or list the inputs to the "
        "remaining operation. Leave the requested final arithmetic unevaluated."
        + option_rule
    )


def normalize_math(text):
    text = re.sub(r"[⁰¹²³⁴⁵⁶⁷⁸⁹]+", lambda m: "**" + m.group().translate(SUPERSCRIPTS), text)
    text = re.sub(r"\\(?:left|right|qquad|quad|,|;|!)", "", text)
    for cmd, value in ((r"\times", "*"), (r"\cdot", "*"), (r"\div", "/"),
                       (r"\bmod", "%"), (r"\mod", "%"), (r"\(", ""), (r"\)", ""),
                       (r"\[", ""), (r"\]", ""), ("$", ""), ("×", "*"), ("÷", "/"),
                       ("−", "-"), ("–", "-"), ("[", "("), ("]", ")")):
        text = text.replace(cmd, value)
    text = re.sub(r"\^\{([^{}]+)\}", r"**(\1)", text)
    text = re.sub(r"\\sqrt\s*\{([^{}]+)\}", r"sqrt(\1)", text)
    text = re.sub(r"\\(?:d?frac|tfrac)\s*\{([^{}]+)\}\s*\{([^{}]+)\}", r"((\1)/(\2))", text)
    text = re.sub(r"√\s*(\d+)", r"sqrt(\1)", text)
    text = re.sub(r"\\(?:d?binom|tbinom)\s*\{(\d+)\}\s*\{(\d+)\}", r"comb(\1, \2)", text)
    text = re.sub(r"\b(?:C|comb|choose)\s*\(\s*(\d+),\s*(\d+)\s*\)", r"comb(\1, \2)", text)
    text = re.sub(r"(?<!\w)(\d+)!(?!\w)", r"fact(\1)", text)
    for command, name in (("lfloor", "floor("), ("rfloor", ")"),
                          ("lceil", "ceil("), ("rceil", ")"),
                          ("lvert", "|"), ("rvert", "|")):
        text = text.replace("\\" + command, name)
    text = re.sub(r"\|([^|\n]+)\|", r"abs(\1)", text)
    text = re.sub(rf"(?<=\d)(?={FUNCTION}\()", "*", text)
    text = text.replace("{", "(").replace("}", ")")
    text = re.sub(r"(?<=\d)\s+(?:volts?|amperes?|amps?)\b", "", text, flags=re.I)
    text = re.sub(r"\btimes\b", "*", text, flags=re.I)
    text = re.sub(r"\bdivided by\b", "/", text, flags=re.I)
    return re.sub(r"(?<=\d),(?=\d{3}\b)", "", text.replace("^", "**"))


def number(node, bindings):
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return Decimal(str(node.value))
    if isinstance(node, ast.Name) and node.id in bindings:
        return bindings[node.id]
    if isinstance(node, ast.UnaryOp) and type(node.op) in (ast.UAdd, ast.USub):
        value = number(node.operand, bindings)
        return -value if isinstance(node.op, ast.USub) else value
    if isinstance(node, ast.BinOp):
        left, right = number(node.left, bindings), number(node.right, bindings)
        if type(node.op) in OPERATORS:
            return OPERATORS[type(node.op)](left, right)
        if isinstance(node.op, ast.Pow):
            if right == Decimal("0.5"):
                return left.sqrt()
            if -1000 <= right <= 1000 and right == right.to_integral_value():
                return left ** int(right)
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and not node.keywords:
        name = node.func.id
        values = [number(a, bindings) for a in node.args]
        if name == "abs" and len(values) == 1:
            return abs(values[0])
        if name == "sqrt" and len(values) == 1:
            return values[0].sqrt()
        if name in ("floor", "ceil") and len(values) == 1:
            return Decimal((math.floor if name == "floor" else math.ceil)(values[0]))
        if all(0 <= v <= 1000 and v == v.to_integral_value() for v in values):
            arguments = [int(v) for v in values]
            if name == "fact" and len(arguments) == 1:
                return Decimal(math.factorial(*arguments))
            functions = {"comb": math.comb, "lcm": math.lcm, "gcd": math.gcd}
            if name in functions and len(arguments) == 2:
                return Decimal(functions[name](*arguments))
    raise ValueError("Unsupported arithmetic")


def calculate(expression, bindings=None, *, operation=True):
    try:
        with localcontext() as ctx:
            ctx.prec = 60
            tree = ast.parse(expression.strip(), mode="eval").body
            if operation and not isinstance(tree, (ast.BinOp, ast.Call)):
                return None
            out = number(tree, bindings or {})
            return out if out.is_finite() else None
    except (DecimalException, ValueError, SyntaxError, RecursionError):
        return None


def options(item):
    return dict(OPTION.findall(item["question"]))


def option_value(text):
    expr = normalize_math(text).strip()
    expr = re.sub(r"\s+(?:miles?|years?|dollars?|hours?|[a-z]+(?:/[a-z]+)?)[.]?$", "", expr, flags=re.I)
    if expr.endswith(("%", "°")):
        expr = expr[:-1].strip()
    return calculate(expr, operation=False)


def option_matches(value, values, *, permit_integer_rounding=False):
    distances = {}
    for label, target in values.items():
        if target is None:
            continue
        distance = abs(value - target)
        precision = target.as_tuple().exponent
        tolerance = Decimal("1e-40")
        if precision < 0 or permit_integer_rounding:
            tolerance = Decimal(5).scaleb(precision - 1)
        if distance <= tolerance:
            distances[label] = distance
    closest = min(distances.values(), default=None)
    return [label for label, distance in distances.items() if distance == closest]


def eligible(expression, item, bindings=None):
    value = calculate(expression, bindings)
    if value is None:
        return None
    if item["kind"] == "integer":
        integer = value.to_integral_value()
        return str(int(integer)) if 0 <= integer <= 999 and abs(value - integer) < Decimal("1e-40") else None
    target = REQUEST.split(OPTION.split(item["question"], maxsplit=1)[0])[-1]
    matches = option_matches(value, {label: option_value(text) for label, text in options(item).items()},
                             permit_integer_rounding=bool(CONTINUOUS_TARGET.search(target)))
    return matches[0] if len(matches) == 1 else None


def normalize_choice_calculation(excerpt, item):
    excerpt = ANNOTATED_AMOUNT.sub("", excerpt)
    match = PRICE_RATE_PRODUCT.search(excerpt)
    if match is None:
        return excerpt
    unit = match["currency"].lower().rstrip("s")
    denominated = re.compile(r"\b" + unit + r"s?[.]?$", re.I)
    choices = [choice.strip() for choice in options(item).values()]
    if choices and all(denominated.search(choice) or (unit == "dollar" and choice.startswith("$"))
                       for choice in choices):
        lead = excerpt[:match.start()]
        # A deictic continuation borrows its target from the preceding caption.
        if re.fullmatch(r"(?:so\s+)?that(?:['’]s|\s+is)\s*", lead, re.I):
            lead = ""
        return lead + f'{match["quantity"]} * {match["rate"]}' + excerpt[match.end():]
    return excerpt


def nonnegative_polynomial(node, variable):
    if isinstance(node, ast.Name):
        return node.id == variable
    if isinstance(node, ast.Constant):
        return type(node.value) in (int, float) and node.value >= 0
    if isinstance(node, ast.BinOp):
        if isinstance(node.op, (ast.Add, ast.Mult)):
            return nonnegative_polynomial(node.left, variable) and nonnegative_polynomial(node.right, variable)
        if isinstance(node.op, ast.Div) and isinstance(node.right, ast.Constant):
            return (type(node.right.value) in (int, float) and node.right.value > 0
                    and nonnegative_polynomial(node.left, variable))
        if isinstance(node.op, ast.Pow) and isinstance(node.right, ast.Constant):
            return (type(node.right.value) is int and node.right.value > 0
                    and nonnegative_polynomial(node.left, variable))
    return False


def positive_threshold_certificate(item, question, target, statement):
    requested = POSITIVE_THRESHOLD.search(normalize_math(target).strip().rstrip(".!?"))
    if not requested or not (derived := POSITIVE_THRESHOLD.search(statement)):
        return None
    variable = requested["variable"]
    relation = requested["relation"]
    limit = Decimal(requested["limit"])
    if (derived["variable"] != variable or derived["relation"] != relation
            or Decimal(derived["limit"]) != limit
            or not re.search(r"\bpositive integer\s+" + re.escape(variable) + r"\b", normalize_math(question))):
        return None
    choices = {label: option_value(choice) for label, choice in options(item).items()}
    if not choices or any(n is None or n != n.to_integral_value() or n < 1
                          for n in choices.values()):
        return None
    expression = re.sub(r"(?<=\d)(?=[A-Za-z(])|(?<=[A-Za-z)])(?=\()", "*", derived["expression"])
    try:
        tree = ast.parse(expression.strip(), mode="eval").body
        if not nonnegative_polynomial(tree, variable):
            return None
    except (SyntaxError, RecursionError):
        return None
    compare = operator.gt if relation == ">" else operator.ge
    # Nonnegative polynomial coefficients guarantee monotonicity on positive integers.
    # Check the preceding integer too, even when it is not a listed choice.
    for label, candidate in sorted(choices.items(), key=lambda entry: entry[1]):
        value = calculate(expression, {variable: candidate})
        if value is None:
            return None
        if not compare(value, limit):
            continue
        previous = calculate(expression, {variable: candidate - 1})
        if (list(choices.values()).count(candidate) != 1
                or (candidate != 1 and (previous is None or compare(previous, limit)))):
            return None
        return {"kind": "positive_integer_threshold", "expression": f"{expression} {relation} {limit}",
                "source": statement, "derived": label}
    return None


def named_shoelace_scope(trace, shape):
    if not shape.group(2) or "shoelace" not in trace.lower():
        return ""
    names = list(NAMED_SHAPE.finditer(trace))
    if not names or names[-1].group(2) != shape.group(2):
        return ""
    scope = trace[names[-1].end():]
    method = re.search(r"\bshoelace\b", scope, re.I)
    return scope[method.end():] if method else ""


def shoelace_certificate(item, scope, excerpt):
    equation = SHOELACE_DIFFERENCE.search(excerpt)
    if not equation:
        return None
    if not all(re.search(r"(?im)^\s*" + re.escape(var) + r"\s*=", scope) for var in equation.groups()):
        return None
    arithmetic = excerpt.rsplit("=", 1)[-1].strip()
    expression = f"abs({arithmetic}) / 2"
    if derived := eligible(expression, item):
        return {"kind": "shoelace_difference_to_area", "expression": expression,
                "source": excerpt, "derived": derived}
    return None


def shoelace_term_certificate(item, shape, scope):
    if not (sum_statement := SHOELACE_TERM_SUM.search(scope)):
        return None
    expected = [str(n) for n in range(1, len(shape.group(2)) + 1)]
    terms = re.findall(r"term(\d+)", sum_statement["terms"], re.I)
    if terms != expected or not all(re.search(r"(?im)^\s*term" + term + r"\s*:", scope) for term in terms):
        return None
    arithmetic = normalize_math(sum_statement["values"]).strip()
    terms = re.split(r"\s*\+\s*", arithmetic)
    signed = r"[+-]?\d+(?:\.\d+)?"
    if len(terms) != len(expected) or not all(re.fullmatch(rf"(?:{signed}|\({signed}\))", term) for term in terms):
        return None
    expression = f"abs({arithmetic}) / 2"
    if derived := eligible(expression, item):
        return {"kind": "shoelace_term_sum_to_area", "expression": expression,
                "source": sum_statement.group().strip(), "derived": derived}
    return None


def declares_requested_quantity(trace, context, request):
    assignment = re.search(r"\b([A-Za-z])\s*=\s*$", context)
    if not assignment:
        return False
    declarations = [m for m in QUANTITY_DECLARATION.finditer(trace) if (m["variable"] or m["alias"]) == assignment[1]]
    if not declarations:
        return False
    latest = declarations[-1]
    role = (latest["role"] or latest["alias_role"]).lower()
    noun = re.split(r"\s+(?:of|for)\s+", role, maxsplit=1)[0].strip()
    return noun in TARGET_WORDS and re.search(r"\b" + noun + r"\b", request) is not None


def extremal_count_certificate(item, count, tail, context, expression):
    extremum = "maximum" if count["direction"].lower() == "most" else "minimum"
    counted = r"\b" + re.escape(count["counted"]) + r"\b"
    predicate = r"\b" + re.escape(count["predicate"]) + r"\b"
    if not all(re.search(term, context, re.I) for term in (TARGET_WORDS[extremum], counted, predicate)):
        return None
    # An extremal count requires an admissible construction attaining the bound.
    # A calculation that counts the objects without their required property can
    # produce an available answer choice even when the derivation is incomplete.
    attainment = None
    for sentence in re.split(r"(?<=[.!?])\s+|\n+", tail[-1600:]):
        if sentence.endswith("?") or re.search(r"\b(?:cannot|could not|not|impossible)\b", sentence, re.I):
            continue
        if ATTAINED_BOUND.search(sentence):
            attainment = sentence.strip()
    if attainment and (derived := eligible(expression, item)):
        return {"kind": "attained_constrained_count", "expression": expression,
                "source": "\n".join(tail.splitlines()[-3:]), "attainment": attainment, "derived": derived}
    return None


def bound_target_value(item, question, target, tail, statement):
    if not re.match(r"\s*(?:the\s+)?value\s+of\b", target, re.I):
        return None
    binding = BOUND_VALUE.search(normalize_math(statement))
    if not binding:
        return None
    formula, variable, operand = binding.group("formula", "variable", "binding")
    given = re.search(rf"\b{re.escape(variable)}\s*=\s*(.+?)(?=[.,;]\s|\?|$)", normalize_math(question))
    value = calculate(operand, operation=False)
    if not given or value is None or value != calculate(given[1], operation=False):
        return None
    # The preceding derivation has to identify this as the requested expression.
    recent = STATEMENT_BREAK.split(tail[-1600:])[-6:-1]
    original = next((caption for clause in reversed(recent)
                     if (caption := VALUE_TARGET_CAPTION.search(normalize_math(clause)))), None)
    if original is None or TENTATIVE_STATEMENT.search(original.string):
        return None
    result = original.string[original.end():].rsplit("=", 1)[-1].rstrip(" .")
    if re.sub(r"\s+", "", result) != re.sub(r"\s+", "", formula):
        return None
    if derived := eligible(formula, item, {variable: value}):
        return {"kind": "bound_target_value", "expression": formula, "source": statement,
                "inputs": {variable: operand}, "derived": derived}
    return None


def certificate(item, text):
    question = OPTION.split(item["question"], maxsplit=1)[0]
    target_text = REQUEST.split(question)[-1]
    request = target_text.lower()
    tail = text.rstrip(" \t\n.!?;,")
    lines = [line.strip() for line in tail.splitlines() if line.strip()]
    if not lines:
        return None
    statements = STATEMENT_BREAK.split(lines[-1])
    statement = statements[-1]
    if TENTATIVE_STATEMENT.search(statement):
        return None
    if "sum" in request and (match := RESULT_LIST.search(tail)):
        expression = "+".join(re.findall(r"\d+", match["values"]))
        if (re.search(r"\b" + match["role"].lower() + r"\b", request)
                and (derived := eligible(expression, item))):
            return {"kind": "exhaustive_list_to_sum", "expression": expression,
                    "source": match.group(), "derived": derived}
    # The final request sometimes already gives the operation, for example N-2025.
    target = REQUESTED_EXPRESSION.match(target_text)
    difference = re.search(r"\bdifference between\s*\$([A-Za-z]\w*)\$\s+and\s+\$(\d+)\.?\$",
                           target_text, re.I)
    target_math = (normalize_math(target.group(1)).strip().removesuffix(".") if target else
                   f"{difference.group(1)}-{difference.group(2)}" if difference else "")
    if target_math:
        bindings = {}
        binding_statements = {}
        original = normalize_math(tail)
        boundaries = [0, *(m.end() for m in STATEMENT_BREAK.finditer(original)), len(original)]
        new_assignment = False
        for variable in sorted(set(re.findall(r"\b[a-zA-Z_]\w*\b", target_math))):
            pattern = (r"\b" + re.escape(variable) + r"\s*(?:=|is)\s*"
                       r"(-?\d+(?:\.\d+)?)\s*(?=[,.;\n]|(?:\s+and\b)|$)")
            if known := list(re.finditer(pattern, original)):
                latest = known[-1]
                boundary = bisect_right(boundaries, latest.start())
                if TENTATIVE_STATEMENT.search(original, boundaries[boundary - 1], boundaries[boundary]):
                    continue
                bindings[variable] = Decimal(latest.group(1))
                binding_statements[variable] = latest.group()
                new_assignment |= latest.end() == len(original)
        if new_assignment and (derived := eligible(target_math, item, bindings)):
            return {"kind": "stated_target_with_numeric_input", "expression": target_math,
                    "source": "\n".join(binding_statements.values()),
                    "inputs": {k: str(v) for k, v in bindings.items()}, "derived": derived}
    # Bind the calculation to its own assertion, or to an adjacent display-math caption.
    excerpt = normalize_math(statement).rstrip(" \t\n.!?;,")
    if item["kind"] == "choice":
        excerpt = normalize_choice_calculation(excerpt, item)
        if proof := positive_threshold_certificate(item, question, target_text, excerpt):
            return proof
        if proof := bound_target_value(item, question, target_text, tail, statement):
            return proof
    shape = AREA_TARGET.search(target_text)
    scope = named_shoelace_scope(tail, shape) if shape else ""
    if scope and (proof := (shoelace_certificate(item, scope, excerpt)
                            or shoelace_term_certificate(item, shape, scope))):
        return proof
    if match := NUMERIC_TAIL.search(excerpt):
        expression = match.group(1).strip()
        context = excerpt[:match.start()].rstrip()
        if "=" in statement and expression != excerpt.rsplit("=", 1)[-1].strip():
            # A numeric suffix of an unresolved equation is not an admissible expression.
            return None
        if context.endswith(("+", "-", "*", "/", "(", "[")):
            return None
        if not context or ARITHMETIC_LEAD.fullmatch(context):
            if len(statements) > 1:
                context = normalize_math(statements[-2])
            elif len(lines) > 1:
                context = normalize_math(lines[-2])
        # Re-expressing a listed option is not a derivation of the requested quantity.
        if item["kind"] == "choice" and OPTION_REFERENCE.search(context):
            return None
        if count := CONSTRAINED_COUNT.search(question):
            return extremal_count_certificate(item, count, tail, context, expression)
        counted = re.search(r"\bnumber of such ([a-z]+)\b", request) or COUNTED_ACTION.search(
            normalize_math(target_text),
        )
        if counted:
            noun = counted[1].removesuffix("s")
            if not re.search(r"\b" + re.escape(noun) + r"s?\b", context, re.I):
                return None
        if outcome := COUNTED_OUTCOME.search(request):
            if not re.search(OUTCOME_WORDS[outcome[1]], context, re.I):
                return None
        words = [pattern for key, pattern in TARGET_WORDS.items() if re.search(r"\b"+key+r"\b", request)]
        if outcome:
            words.append(r"\b(?:number|count) of\b")
        if (item["kind"] == "choice" and (
                counted := re.search(r"\btotal\s+number\s+of\s+([a-z]+)\b", request))):
            words.append(r"\btotal\s+" + re.escape(counted[1]) + r"\b")
        if re.search(r"\bhow many\b", question, re.I):
            words.append(TARGET_WORDS["number"])
        if "mean" in request:
            words.append(r"(?:μ|\\mu|\bmu\b)\s*=")
        modulo = re.search(r"remainder when\s*\$?([A-Za-z]\w*)\$?\s+is divided by\s+\$?(\d+)\b",
                           target_text, re.I)
        if modulo:
            variable, divisor = modulo.groups()
            variable = r"\b" + re.escape(variable) + r"\b"
            mod_operator = r"(?:%|(?i:\bmod(?:ulo)?\b))\s*"
            if re.search(variable + r"\s*(?:is\b|=)\s*$", context):
                expression = f"({expression})%{divisor}"
                kind = "remainder_from_derived_total"
            else:
                specified = re.findall(mod_operator + r"(\d+)", context + " " + expression)
                requested = re.search(r"\b(?:requested|final)\s+remainder\b", context, re.I)
                named_operand = re.search(variable + r"\s*" + mod_operator + divisor + r"\b", context)
                if not (named_operand or requested) or any(value != divisor for value in specified):
                    return None
                kind = "unevaluated_target_expression"
            if derived := eligible(expression, item):
                return {"kind": kind, "expression": expression,
                        "source": "\n".join(tail.splitlines()[-3:]), "derived": derived}
            return None
        target_equation = target_math and re.sub(r"\s+", "", target_math) in re.sub(r"\s+", "", context)
        aligned = (bool(re.search(r"\barea\b", context, re.I)) and (
            bool(re.search(r"\b" + shape.group(1) + r"\b", context, re.I))
            or bool(shape.group(2) and shape.group(2) in context)
            or bool(scope and HALF_ABSOLUTE.fullmatch(expression))
        )) if shape else bool(
                       re.search("|".join((GENERIC_TARGET, *words)), context, re.I) or target_equation
                   )
        if not aligned and item["kind"] == "choice" and not shape:
            aligned = declares_requested_quantity(tail, context, request)
        if difference and not target_equation:
            aligned = aligned and re.search(r"(?<!\d)" + difference.group(2) + r"(?!\d)", expression)
        if "proportion" in request and re.search(r"\b(?:carry|carrier)\b", request):
            aligned = aligned and re.search(r"\b(?:heterozygous|carriers?|2\s*pq)\b", context, re.I)
        if "number of lines" in request:
            aligned = aligned and re.search(r"\blines\b", context, re.I)
        if aligned and (derived := eligible(expression, item)):
            return {"kind": "unevaluated_target_expression", "expression": expression,
                    "source": "\n".join(tail.splitlines()[-3:]), "derived": derived}
    return None


def answer_cue(item, text):
    if re.search(r"\\boxed\s*\{|<answer>", text):
        return True
    numbers = [m for m in NUMERIC_ANSWER.finditer(text)
               if m["explicit"] or not EXAMPLE_SCOPE.search(statement_before(text, m.start()))]
    if item["kind"] != "choice":
        return bool(numbers)
    choices = options(item)
    if any(match[1] in choices for pattern in (CHOICE_CUE, EXPLICIT_CHOICE, CHOICE_SENTENCE)
           for match in pattern.finditer(text)):
        return True
    if not numbers:
        return False
    values = {label: option_value(choice) for label, choice in choices.items()}
    # A result for a smaller example can be called an answer in the draft.
    # With numeric choices, only an available choice or an explicit final claim ends the run.
    return any(match["explicit"] or None in values.values()
               or (value := option_value(match["value"])) is None or option_matches(value, values)
               for match in numbers)


def statement_before(text, offset):
    return STATEMENT_BREAK.split(text[max(0, offset - 250):offset])[-1]


def gold_mentions(item, text):
    fractional_answer = False
    if item["kind"] == "integer":
        value = Decimal(item["answer"])
    else:
        option = options(item)[item["answer"]].strip()
        yield from re.finditer(r"(?<!\w)" + re.escape(option) + r"(?!\w|\.\d)", text, re.I)
        value = option_value(option)
        if value is None:
            return
        fractional_answer = LITERAL_FRACTION.search(option) is not None
    for mention in DECIMAL_SURFACE.finditer(text):
        if Decimal(mention.group().replace(",", "").replace("−", "-")) == value:
            yield mention
    if fractional_answer:
        for mention in LITERAL_FRACTION.finditer(text):
            if calculate(normalize_math(mention.group())) == value:
                yield mention


def gold_surface(item, text):
    return next(gold_mentions(item, text), None) is not None


def omit_repeated_options(item, text):
    choices = options(item)
    if len(choices) < 2:
        return text
    lines = [rf"\({label}\)\s+" + r"\s+".join(map(re.escape, option.split()))
             for label, option in choices.items()]
    listing = r"(?:\s*[,;]\s*|\s+)".join(lines)
    return re.sub(r"(?<!\w)" + listing + r"(?!\w|\.\d)",
                  lambda m: m.group() if OPTION_SELECTION_LEAD.search(statement_before(text, m.start()))
                  else "\n", text, flags=re.I)


def incidental_gold_mention(mention, text, target, target_words):
    before = statement_before(text, mention.start())
    after = text[mention.end():mention.end() + 40]
    if EXAMPLE_SCOPE.search(before):
        return True
    if (OPERAND_BEFORE.search(before) or OPERAND_AFTER.match(after)
            or (mention.group()[0] in "+−-" and re.search(r"[\d)]\s*$", before))):
        return True
    if re.search(GENERIC_TARGET, before, re.I):
        return False
    if role := INTERMEDIATE_ROLE.search(before):
        return role["role"].lower() not in target
    assertion = VALUE_ASSERTION.fullmatch(before)
    if not target_words or not assertion:
        return False
    quantity = assertion["quantity"]
    if any(re.search(word, quantity, re.I) for word in target_words):
        return False
    return any(re.fullmatch(word, quantity, re.I) for word in TARGET_WORDS.values())


def unresolved_gold_mention(item, text):
    if item["kind"] == "choice":
        text = omit_repeated_options(item, text)
    target = REQUEST.split(OPTION.split(item["question"], maxsplit=1)[0])[-1].lower()
    words = {pattern for key, pattern in TARGET_WORDS.items() if re.search(r"\b" + key + r"\b", target)}
    return any(not incidental_gold_mention(hit, text, target, words) for hit in gold_mentions(item, text))


def packet(prefix, item, reason, generated):
    if reason != "ready":
        return "", reason
    if answer_cue(item, generated):
        return "", "answer_cue_before_verified_boundary"
    try:
        validate_text(prefix)
    except ValueError:
        return "", "invalid_verified_prefix"
    if unresolved_gold_mention(item, generated):
        return "", "unresolved_gold_mention"
    return prefix, ACCEPTED


class LiveVerifier:
    def __init__(self, tokenizer, spec, item, record, *, reject_candidate=None, find_candidate=certificate):
        self.tokenizer = tokenizer
        self.spec = spec
        self.item = item
        self.record = record
        self.find_candidate = find_candidate
        self.reject_candidate = reject_candidate
        self.rejections = []
        self.selected = ""
        self.last_seen = 0
        self.last_prefix = ""
        self.pending_numeric_boundary = False
        self.events = []
        self.checks = 0
        self.seconds = 0.0
        self.reason = "no_verified_boundary"

    def __call__(self, ids):
        last = self.tokenizer.decode(ids[-1:].tolist() if hasattr(ids, "tolist") else ids[-1:],
                                     skip_special_tokens=False)
        if not (self.pending_numeric_boundary or any(char in last for char in BOUNDARY_CHARS) or "equal" in last.lower()
                or last == self.spec.closing):
            if not (any(char.isdigit() for char in last) or re.search(r"\b[A-Z]\b", last)):
                return False
            tail = ids[-32:]
            recent = self.tokenizer.decode(tail.tolist() if hasattr(tail, "tolist") else tail,
                                           skip_special_tokens=False)
            if not answer_cue(self.item, recent):
                return False
        raw = self.tokenizer.decode(ids.tolist() if hasattr(ids, "tolist") else ids,
                                    skip_special_tokens=False)
        head, opened, text = raw.partition(self.spec.opening)
        if not opened or head.strip():
            return False
        text, closed, _ = text.partition(self.spec.closing)
        if "\ufffd" in text:
            return False
        self.pending_numeric_boundary = not closed and bool(INCOMPLETE_NUMERIC_PUNCTUATION.search(text))
        if answer_cue(self.item, text):
            self.reason = "answer_cue_before_verified_boundary"
            return True
        ends = [m.start() if "=" == m.group() or "equal" in m.group() else m.end()
                for m in BOUNDARY.finditer(text, max(0, self.last_seen - 18))]
        if closed:
            ends.append(len(text))
        for end in dict.fromkeys(ends):
            if end < self.last_seen or (self.pending_numeric_boundary and end == len(text)):
                continue
            prefix = text[:end].strip()
            if not prefix or prefix == self.last_prefix:
                continue
            self.last_prefix = prefix
            started = time.perf_counter()
            proof = self.find_candidate(self.item, prefix)
            rejected = self.reject_candidate(self.item, prefix, proof) if proof and self.reject_candidate else None
            self.seconds += time.perf_counter() - started
            self.checks += 1
            if rejected:
                if not self.rejections or self.rejections[-1]["reason"] != rejected:
                    self.rejections.append({"trace_chars": end, "donor_tokens": len(ids),
                                            "prefix_digest": digest(prefix), "reason": rejected})
                    self.record(self)
                continue
            if proof is not None:
                self.selected, self.reason = prefix, "ready"
                self.events.append({"trace_chars": end, "prefix_digest": digest(prefix),
                                    "donor_tokens": len(ids), "proof": proof})
                self.record(self)
                return True
            if self.checks % 32 == 0:
                self.record(self)
        self.last_seen = len(text)
        return False
