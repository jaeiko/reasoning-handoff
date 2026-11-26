"""Prospective, answer-key-blind handoff selection for the calculation cohorts."""
import ast
import math
import re
from decimal import Decimal

from . import verified_handoff as v
from .core import validate_text


VERSION = "finishable_pre_answer_v6"
VARIABLES = r"[A-Za-z](?:(?:\s*,\s*(?:and\s+)?|\s+and\s+)[A-Za-z])*"
DOMAIN = r"(?P<domain>positive|non[- ]?negative|negative)?\s*(?P<type>integers?|real numbers?)"
AFTER = re.compile(rf"\b(?P<vars>{VARIABLES})\s+(?:is|are)\s+(?:all\s+)?(?:an?\s+)?(?:(?:relatively prime|coprime|distinct)\s+)?{DOMAIN}\b", re.I)
BEFORE = re.compile(rf"\b{DOMAIN}\s+(?P<vars>{VARIABLES})(?=\s*[,.;:]|\s+(?:such|with|satisf|where|and\b)|$)", re.I)
COPRIME_PAIR = re.compile(r"\b([A-Za-z])\s+and\s+([A-Za-z])\s+are\s+(?:relatively prime|coprime)\b", re.I)
ASSIGNMENT = r"\b{variable}\s*(?:=|\bis\b)\s*([+-]?(?:\d+(?:\.\d+)?|\.\d+))(?=\s*(?:[,;]|\.(?!\d)|\n|$|\band\b))"


def public_item(item):
    return {key: item[key] for key in ("id", "dataset", "kind", "question")}


def donor_question(item):
    return v.donor_prompt(item) + (
        " Check the inputs against the explicit conditions of the problem. State what the "
        "requested final operation acts on, including any required remainder or subtraction. "
        "For division or a remainder you may first derive the numerator or subtotal. "
        "Keep the final operation unevaluated and do not select an option."
    )


def explicit_domains(question):
    stem = v.normalize_math(v.OPTION.split(question, maxsplit=1)[0])
    domains = {}
    for pattern in (BEFORE, AFTER):
        for match in pattern.finditer(stem):
            for var in re.findall(r"\b[A-Za-z]\b", match["vars"]):
                domains[var] = ((match["domain"] or "").lower().replace("-", "").replace(" ", ""),
                                match["type"].lower().startswith("int"))
    return domains


def price_with_public_rate(item, prefix):
    question = v.OPTION.split(item["question"], maxsplit=1)[0]
    request = re.search(r"(?:\bwhat\b.{0,70}\bcost\b|\bhow much\b|\b(?:find|calculate|determine)\b.{0,55}\bcost\b)",
                        question, re.I)
    if not request or re.search(r"\bcost\s+per\b|\bunit (?:cost|price)\b", question[request.start():], re.I):
        return None

    def units(text):
        text = re.sub(r"\bkilowatt[- ]hours?\b", "kWh", text, flags=re.I)
        text = re.sub(r"\bwatt[- ]hours?\b", "Wh", text, flags=re.I)
        return re.sub(r"\bmultiplied by\b", "*", v.normalize_math(text), flags=re.I)

    # Only a stated *total* cost can license a subsequent "that would be ...".
    clauses = v.STATEMENT_BREAK.split(prefix.strip().rstrip(".!?;,"))
    previous = clauses[-2] if len(clauses) > 1 else ""
    line = units(clauses[-1]).strip()
    amount = v.PRICE_RATE_PRODUCT.search(line)
    if not amount or line[amount.end():].strip(" ."):
        return None
    lead = line[:amount.start()].strip(" ,:")
    anaphora = re.fullmatch(r"(?:so,?\s+)?(?:that|this|it)(?:\s+would be|\s+is|['’]s)", lead, re.I)
    caption = previous if anaphora else lead
    if (not re.search(r"\b(?:total (?:electricity |energy )?cost|cost in (?:cents|dollars))\b", caption, re.I)
            or re.search(r"\b(?:subtotal|example|first case|hypothetical)\b", caption, re.I)
            or v.TENTATIVE_STATEMENT.search(caption) or v.TENTATIVE_STATEMENT.search(lead)):
        return None
    currency = amount["currency"].lower().rstrip("s")
    if not all(re.search(r"\b" + currency + r"s?\.?$", choice, re.I) for choice in v.options(item).values()):
        return None
    rates = re.findall(r"(\d+(?:\.\d+)?)\s+" + currency + r"s?\s*(?:/|per\s+)\s*("
                       + re.escape(amount["unit"]) + r")\b", units(question), re.I)
    if not rates or {Decimal(rate) for rate, _ in rates} != {Decimal(amount["rate"])}:
        return None
    expression = amount["quantity"] + " * " + amount["rate"]
    derived = v.eligible(expression, item)
    if derived is None:
        return None
    return {"kind": "total_cost_with_matching_units", "expression": expression, "source": clauses[-1],
            "target_evidence": caption, "public_rate": amount["rate"], "denominator_unit": amount["unit"],
            "derived": derived}


def named_area_target(item):
    if item["kind"] == "integer":
        target = v.AREA_TARGET.search(v.REQUEST.split(item["question"])[-1])
        if target and target[2]:
            return target
    return None


def threshold_target(item):
    if item["kind"] == "choice":
        question = v.OPTION.split(item["question"], maxsplit=1)[0]
        target = v.REQUEST.split(question)[-1]
        requested = v.POSITIVE_THRESHOLD.search(v.normalize_math(target).strip().rstrip(".!?"))
        if requested:
            return question, target, requested
    return None


def derived_threshold(item, prefix, threshold):
    # A cutoff needs the provider's equivalent inequality and its preceding derivation.
    question, target, requested = threshold
    sentences = [s.strip(" .!?;,") for s in re.split(r"(?<=[.!?])\s+|\n+", prefix[-3500:].strip()) if s.strip()]
    if len(sentences) < 3:
        return None
    statement = v.normalize_math(sentences[-1])
    solve = re.search(r"\b(?:we|I) (?:need to|must|have to) solve\s+(.+?)\s*(>=?)\s*(\d+(?:\.\d+)?)$", statement, re.I)
    if not solve or v.TENTATIVE_STATEMENT.search(statement) or v.EXAMPLE_SCOPE.search(statement):
        return None
    var = requested["variable"]
    expression = re.sub(r"\s+", "", solve[1])
    definition = v.normalize_math(sentences[-2])
    if (not re.search(r"\bformula\b.*?\b(?:is|equals)\s+", definition, re.I)
            or not re.sub(r"\s+", "", definition).endswith(expression)
            or v.TENTATIVE_STATEMENT.search(definition) or v.EXAMPLE_SCOPE.search(definition)):
        return None
    for earlier in reversed(sentences[-7:-2]):
        match = v.POSITIVE_THRESHOLD.search(v.normalize_math(earlier))
        if (match and match["variable"] == var and match["relation"] == requested["relation"]
                and Decimal(match["limit"]) == Decimal(requested["limit"]) and not v.TENTATIVE_STATEMENT.search(earlier)
                and not v.EXAMPLE_SCOPE.search(earlier)):
            normalized = f"smallest {var} such that {solve[1]} {solve[2]} {solve[3]}"
            if proof := v.positive_threshold_certificate(item, question, target, normalized):
                return {**proof, "source": sentences[-1], "derivation": [earlier, sentences[-2]]}
    return None


def shoelace_area_chain(item, prefix, target):
    line = prefix.rstrip(" .!?;,\n").rsplit("\n", 1)[-1]
    if "|" not in line or not re.search(r"\barea\s+(?:is|=)", line, re.I):
        return None
    line = re.sub(r"(?<=\d)\s+(?=abs\()", "*", v.normalize_math(line))
    if (v.TENTATIVE_STATEMENT.search(line)
            or not re.search(r"\barea\s+(?:is|=)\s*1\s*/\s*2\s*\*\s*abs\(\s*(?:sum|s)_?1\s*-\s*(?:sum|s)_?2\s*\)", line, re.I)
            or not v.named_shoelace_scope(prefix, target)):
        return None
    expression = line.rsplit("=", 1)[-1].strip()
    if not v.HALF_ABSOLUTE.fullmatch(expression):
        return None
    if derived := v.eligible(expression, item):
        return {"kind": "named_polygon_area_chain", "expression": expression, "source": line, "derived": derived}
    return None


def certificate(item, prefix):
    base = v.certificate(item, prefix)
    if base:
        return base
    if item["kind"] != "choice":
        target = named_area_target(item)
        return shoelace_area_chain(item, prefix, target) if target else None
    if "solve" in prefix[-180:].lower() and (threshold := threshold_target(item)):
        if proof := derived_threshold(item, prefix, threshold):
            return proof
    # The receiver sees the original question. A literal input there need not be repeated by the donor.
    if price := price_with_public_rate(item, prefix):
        return price
    question = v.normalize_math(v.OPTION.split(item["question"], maxsplit=1)[0])
    target = v.REQUEST.split(question)[-1]
    if not re.match(r"\s*(?:the\s+)?value\s+of\b", target, re.I):
        return None
    tail = v.STATEMENT_BREAK.split(prefix.strip().rstrip(".!?;,").rstrip())[-1]
    statement = v.normalize_math(tail)
    caption = v.VALUE_TARGET_CAPTION.search(statement)
    if not caption or v.TENTATIVE_STATEMENT.search(statement):
        return None
    expression = statement[caption.end():].rsplit("=", 1)[-1].strip(" .")
    try:
        tree = ast.parse(expression, mode="eval")
    except (SyntaxError, RecursionError):
        return None
    variables = {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)
                 and not re.fullmatch(v.FUNCTION, node.id)}
    if not variables:
        return None
    inputs, values, evidence = {}, {}, {}
    for var in sorted(variables):
        pattern = (r"\b(?:suppose|given|where|let|with)(?:\s+that)?\s+" + re.escape(var)
                   + r"\s*=\s*(.+?)(?=[,;!?]|\.(?!\d)|$)")
        bindings = list(re.finditer(pattern, question, re.I))
        if len(bindings) != 1:
            return None
        literal = bindings[0][1].strip()
        value = v.calculate(literal, operation=False)
        if value is None:
            return None
        inputs[var], values[var], evidence[var] = literal, value, bindings[0][0]
    prediction = v.eligible(expression, item, values)
    if prediction is None:
        return None
    return {"kind": "target_with_question_inputs", "expression": expression, "source": tail,
            "inputs": inputs, "input_origin": "question", "question_evidence": evidence, "derived": prediction}


def reject_candidate(item, prefix, proof):
    inputs = proof.get("inputs", {})
    trace = v.normalize_math(prefix)
    question = v.normalize_math(v.OPTION.split(item["question"], maxsplit=1)[0])
    domains = explicit_domains(item["question"])
    pairs = COPRIME_PAIR.findall(question)
    values = {}
    for var in dict.fromkeys([*domains, *(var for pair in pairs for var in pair)]):
        sign, integer = domains.get(var, ("", False))
        matches = list(re.finditer(ASSIGNMENT.format(variable=re.escape(var)), trace))
        value = v.calculate(str(inputs[var]), operation=False) if var in inputs else None
        if value is None and matches:
            match = matches[-1]
            previous = v.statement_before(trace, match.start())
            if not v.TENTATIVE_STATEMENT.search(previous):
                value = Decimal(match[1])
        if value is None:
            continue
        values[var] = value
        if ((integer and value != value.to_integral_value()) or (sign == "positive" and value <= 0)
                or (sign == "nonnegative" and value < 0) or (sign == "negative" and value >= 0)):
            return f"explicit_domain_violation {var}={value} ({sign} {'integer' if integer else 'real'})"
    for left, right in pairs:
        if left in values and right in values:
            a, b = values[left], values[right]
            if a == a.to_integral_value() and b == b.to_integral_value() and math.gcd(int(a), int(b)) != 1:
                return f"explicit_coprime_violation {left}={a}, {right}={b}"
    return None


def bound_expression(proof):
    def bind(match):
        variable = match[0]
        if variable not in proof.get("inputs", {}):
            return variable
        value = str(proof["inputs"][variable])
        return value if re.fullmatch(r"\d+(?:\.\d+)?", value) else "(" + value + ")"
    return re.sub(r"\b[A-Za-z_]\w*\b", bind, proof["expression"])


AREA_OWNER = re.compile(
    r"(?i:\barea\s+(?:of\s+)?(?:the\s+)?(?:(?:" + v.SHAPES + r")\s+)?)\$?([A-Z]{3,})\b"
)


def unrelated_area_value(text, hit, target, other_names):
    # An unspecified area inherits a name only from the preceding sentence in the same paragraph.
    paragraph = re.split(r"\n\s*\n", text[max(0, hit.start()-650):hit.start()])[-1]
    sentences = re.split(r"(?<=[.!?])\s+", paragraph)
    clause = sentences[-1]
    if not AREA_OWNER.search(clause):
        if len(sentences) < 2 or not re.search(r"\bthe area (?:is|=)", clause, re.I):
            return False
        clause = sentences[-2] + " " + clause
    if (re.search(r"\b(?:answer|final|desired|requested|same area|equal in area)\b", clause, re.I)
            or target[2] in clause or re.search(r"\b" + target[1] + r"\b", clause, re.I)):
        return False
    names = {m[1] for m in AREA_OWNER.finditer(clause)}
    return len(names) == 1 and names <= other_names


def unresolved_source_value(predicted, text):
    target = named_area_target(predicted)
    unresolved = v.unresolved_gold_mention(predicted, text)
    if not target or not unresolved:
        return unresolved
    other_names = {m[2] for m in v.NAMED_SHAPE.finditer(predicted["question"])
                   if set(m[2]) != set(target[2])}
    for clause in re.split(r"(?<=[.!?])\s+|\n+", text):
        if (re.search(r"\b(?:same (?:area|as)|equal (?:area|to|in area)|areas? (?:are|is) equal)\b", clause, re.I)
                and (target[2] in clause or re.search(r"\b" + target[1] + r"\b", clause, re.I))
                and any(name in clause for name in other_names)):
            return True
    request = v.REQUEST.split(predicted["question"])[-1].lower()
    return any(not v.incidental_gold_mention(hit, text, request, {v.TARGET_WORDS["area"]})
               and not unrelated_area_value(text, hit, target, other_names) for hit in v.gold_mentions(predicted, text))


def packet(item, prefix, generated, reason, proof):
    if reason != "ready" or not proof:
        return "", reason
    if v.answer_cue(item, generated):
        return "", "answer_cue_before_verified_boundary"
    # This predicts an answer from the candidate, including when the candidate is wrong.
    # It is never used as the receiver's answer or compared with the benchmark key here.
    predicted = {**item, "answer": proof["derived"]}
    if unresolved_source_value(predicted, generated):
        return "", "possible_candidate_answer_in_source"
    if item["kind"] == "choice":
        text = prefix
    else:
        text = "The requested final calculation is " + bound_expression(proof) + "."
    validate_text(text)
    if v.answer_cue(item, text) or v.unresolved_gold_mention(predicted, text):
        return "", "possible_candidate_answer_in_packet"
    return text, v.ACCEPTED


def assisted_packet(item, original, proof):
    """Only evaluate a proper operand of / or %, or a nested quotient. Never the root."""
    if not original or not proof:
        return original, None
    expression = bound_expression(proof)
    try:
        root = ast.parse(expression.strip(), mode="eval").body
    except (SyntaxError, RecursionError):
        return original, None
    total = v.calculate(expression)
    if total is None:
        return original, None
    for node in ast.walk(root):
        if not isinstance(node, ast.BinOp) or not isinstance(node.op, (ast.Mod, ast.Div)):
            continue
        candidates = (node.left, node.right) if node is root else (node, node.left, node.right)
        for child in candidates:
            sub = ast.unparse(child)
            value = v.calculate(sub)
            if value is None or value == total or abs(value) > 10 ** 24:
                continue
            number = format(value, ".12f").rstrip("0").rstrip(".")
            if Decimal(number) == 0 and value != 0:
                continue
            evidence = f"Intermediate calculation: {sub} " + ("= " if Decimal(number) == value else "≈ ") + number + "."
            candidate = original + "\n" + evidence
            predicted = {**item, "answer": proof["derived"]}
            if (v.answer_cue(item, candidate) or v.gold_surface(predicted, number)
                    or v.unresolved_gold_mention(predicted, candidate)):
                continue
            return candidate, {"origin": "external_arithmetic", "operand": sub, "value": number,
                               "exact": Decimal(number) == value}
    return original, None
