"""Gold-independent input masks and prospective hint boundaries for the additional datasets."""

import ast
import csv
import json
import random
import re
from pathlib import Path

from . import stage_stop
from .aime25_inputs import (
    CORRECTED_ITEMS_DIGEST,
    SOURCE_REPO,
    SOURCE_REVISION,
    repair_question,
    repaired_source_metadata,
    validate_source_metadata,
)
from .core import digest, validate_text


OPEN = stage_stop.OPEN
STOPS = stage_stop.STOPS
COUNTS = {"aime2025": 30, "musr": 24, "supergpqa": 24}
MASKS = Path(__file__).resolve().parents[2] / "manifests" / "stage_domain_masks.json"
SOURCES = {
    "aime2025": (
        SOURCE_REPO,
        SOURCE_REVISION,
        "test",
        "b4e273c02d3e7fe1b74b59eae768fc8230bfb0f79539890cb56f4361caac0331",
    ),
    "musr": (
        "TAUR-Lab/MuSR",
        "7c365b439a222150f317764d4f16ae6c96d7d94a",
        "object_placements",
        "98cd17d2c9ea53664e274365e901c90dfcaa40d17547dfbd369f1cd26fd2a81c",
    ),
    "supergpqa": (
        "m-a-p/SuperGPQA",
        "4430d4458112c7d4497fdcf94d7cc223313d6acf",
        "train",
        "28b998e70205ee95e540317b5adc06a06552a3961fb50b153df126b833f7a910",
    ),
}
# Canonical rows include original questions, options, keys, the masked donor view and its selection.
FROZEN = {
    "musr": "222cbaf514994932a995a915ab3d9a097c77ec8a3345f7be3b0fcdbecd9badcd",
    "supergpqa": "80901c5aed76304a616aee77274865289ece3b0a1865498aebd09f301ddc10fe",
    "aime2025": "00223ea3b71494f307ddf3c365922dd9ebfa14cd98478a329b98c7475e1fe3a4",
}
EXPLICIT = re.compile(
    r"\\boxed\s*\{|</?answer\b|\b(?:final[ _](?:answer|result)|correct (?:answer|option|choice)|the answer)\s*(?:is|=|:)|\b(?:choose|pick|select)\s+(?:(?:option|choice)\s+[A-J]\b|(?-i:[A-J])(?=\s*(?:[.,!;:]|$)))",
    re.I,
)
ACTION = re.compile(
    r"\b(?:track|check|trace|follow|compare|identify|consider|examine|focus|express|use|determine|find|set|factor|apply|look|analy[sz]e|derive|rewrite|let|calculate|count|note|observe|relate|model|list|establish|represent|compute|connect|determine|inspect|start|form|label|solve|isolate|notice|map|locate|review|recall|monitor|link|assess|first|identify|simplify)\w*\b",
    re.I,
)


def choices(stem, options):
    if not 2 <= len(options) <= 26 or len({s.strip().casefold() for s in options}) != len(options):
        raise ValueError("Empty, duplicate or invalid choice domain")
    if any(not s.strip() or re.search(r"(?m)^\([A-Z]\)\s", s) for s in options):
        raise ValueError("Ambiguous or blank option")
    return stem + "\n" + "\n".join(f"({chr(65 + i)}) {s}" for i, s in enumerate(options))


def choice_pattern(option):
    # Match a place as whole words, including an optional possessive apostrophe variant.
    words = re.split(r"[\W_]+", option.casefold().replace("’", "'").strip())
    return re.compile(
        r"(?<!\w)" + r"[\W_]+".join(re.escape(w) for w in words if w) + r"(?!\w)", re.I
    )


def math_view(stem, specs, trim_example=False):
    view = re.sub(r"\[asy\].*?\[/asy\]", "", stem, flags=re.S | re.I)
    if trim_example:
        # The equality in the question expands the same product through its numeric endpoint.
        view, matches = re.subn(
            r"(\\prod.*?)( = \\frac\{\\log_4.*?)\\\]", r"\1\\]", view, flags=re.S
        )
        if matches != 1:
            raise ValueError("Expected one expanded product")
    for before, after, count in specs:
        if view.count(before) != count or before == after:
            raise ValueError(f"Unexpected occurrences of {before!r} in {stem[:70]}")
        view = view.replace(before, after)
    return view


def musr_rows(path):
    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    order = list(enumerate(rows))
    random.Random(20261124).shuffle(order)
    selected, seen = [], set()
    for i, r in order:
        text = r["narrative"].strip()
        if digest(text) in seen:
            continue
        opts = ast.literal_eval(r["choices"])
        if not isinstance(opts, list) or not all(isinstance(s, str) and s.strip() for s in opts):
            raise ValueError("Invalid MuSR locations")
        patterns = [choice_pattern(s) for s in opts]
        if not all(pattern.search(text) for pattern in patterns):
            continue
        sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", text) if s.strip()]
        if len(sentences) < 3:
            continue
        # Identical placeholder for all candidate locations. No mapping of aliases to choices.
        clue = "\n".join(f"S{j}. {s}" for j, s in enumerate(sentences, 1)) + "\n\n" + r["question"]
        for pattern in sorted(patterns, key=lambda x: len(x.pattern), reverse=True):
            clue = pattern.sub("[location]", clue)
        key = int(r["answer_index"])
        if not 0 <= key < len(opts) or opts[key] != r["answer_choice"]:
            raise ValueError("MuSR zero-based index and answer text disagree")
        selected.append(
            {
                "id": f"musr/object_placements/{i}",
                "dataset": "musr",
                "kind": "choice",
                "question": choices(text + "\n\n" + r["question"], opts),
                "answer": chr(65 + key),
                "stage_schema": {
                    "view": clue,
                    "mode": "story",
                    "locations": opts,
                    "sentences": len(sentences),
                },
                "narrative_digest": digest(text),
            }
        )
        seen.add(digest(text))
        if len(selected) == COUNTS["musr"]:
            break
    return selected


def prepare_rows(name, path):
    import hashlib

    repo, revision, split, checksum = SOURCES[name]
    if hashlib.sha256(path.read_bytes()).hexdigest() != checksum:
        raise ValueError(f"Unexpected {name} source file")
    source = {"repo": repo, "revision": revision, "split": split, "source_sha256": checksum}
    if name == "musr":
        return musr_rows(path), source
    masks = json.loads(MASKS.read_text())[name]
    items, repairs = [], []
    for line in path.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        key = str(row["id"] if name == "aime2025" else row["uuid"])
        if key not in masks:
            continue
        stem = row["problem"] if name == "aime2025" else row["question"]
        if name == "aime2025":
            stem, repair = repair_question(stem, key, revision=revision)
            if repair:
                repairs.append(repair)
            kind, question, gold = "integer", stem, str(row["answer"])
        else:
            if row["field"] != "Mathematics" or row["is_calculation"] is not True:
                raise ValueError("Wrong SuperGPQA field or calculation status")
            opts, gold = row["options"], row["answer_letter"]
            if (
                len(gold) != 1
                or not "A" <= gold <= "Z"
                or not 0 <= ord(gold) - 65 < len(opts)
                or opts[ord(gold) - 65].strip() != row["answer"].strip()
            ):
                raise ValueError("SuperGPQA option letter and text disagree")
            kind, question = "choice", choices(stem, opts)
        items.append(
            {
                "id": f"{name}/{split}/{key}",
                "dataset": name,
                "kind": kind,
                "question": question,
                "answer": gold,
                "stage_schema": {
                    "mode": "math",
                    "view": math_view(stem, masks[key], name == "aime2025" and key == "18"),
                },
            }
        )
    if len(items) != len(masks) or len({i["id"] for i in items}) != len(items):
        raise ValueError("Missing or repeated source ID")
    if name == "aime2025":
        baseline = [{k: v for k, v in i.items() if k != "stage_schema"} for i in items]
        random.Random(20261022).shuffle(baseline)
        if digest(baseline) != CORRECTED_ITEMS_DIGEST:
            raise ValueError("Receiver inputs differ from the verified repaired AIME 30")
        source = repaired_source_metadata(source, repairs)
        validate_source_metadata(source)
    random.Random(20261124).shuffle(items)
    return items, source


def donor_prompt(item):
    if item.get("dataset", "mmlupro") == "mmlupro":
        return stage_stop.donor_prompt(item)
    schema = item["stage_schema"]
    view = schema["view"]
    validate_text(view)
    if schema["mode"] == "math":
        task = (
            "In the already open <plan> block, use one short sentence to state a concrete method. "
            "No equation or answer in the plan. Close </plan>. Immediately write <relation>lhs = rhs</relation> "
            "with the FIRST useful intermediate equation, before substituting numbers or solving for the requested answer. "
            "Use plain ASCII variable names that describe the quantities, ordinary arithmetic, ** for powers and parentheses. "
            "Do not compute a final result, reconstruct bracketed data, choose an option or state an answer."
        )
    elif schema["mode"] == "story":
        task = (
            "In the already open <plan> block, use one short sentence to say whose knowledge or observation to track. "
            "Close </plan>. Immediately write <relation>Sx and Sy: one intermediate deduction</relation>, "
            "replacing the example IDs with two different numbered sentences that support the deduction. "
            "Name who saw or missed an event. Do not name a location, identify a choice, or say where the person will look."
        )
    else:
        raise ValueError("Unknown stage hint type")
    return view + "\n\nWrite a hint for another solver. " + task


def symbolic_step(relation):
    if relation.count("=") != 1 or len(relation) > 220:
        return False
    text = relation.replace("^", "**").replace("×", "*").replace("÷", "/")
    try:
        expr = [ast.parse(part.strip(), mode="eval") for part in text.split("=")]
    except (SyntaxError, ValueError, RecursionError):
        return False
    if any(not any(isinstance(n, ast.Name) for n in ast.walk(half)) for half in expr):
        return False
    nodes = [n for half in expr for n in ast.walk(half)]
    allowed = (
        ast.Expression,
        ast.Load,
        ast.Name,
        ast.Constant,
        ast.BinOp,
        ast.UnaryOp,
        ast.Call,
        *stage_stop.OPERATORS,
    )
    if any(not isinstance(n, allowed) for n in nodes):
        return False
    for n in nodes:
        if isinstance(n, ast.Call) and (
            not isinstance(n.func, ast.Name) or not n.args or n.keywords
        ):
            return False
        if isinstance(n, ast.Constant) and type(n.value) not in (float, int):
            return False
    called = {n.func.id for n in nodes if isinstance(n, ast.Call)}
    variables = {n.id for n in nodes if isinstance(n, ast.Name)} - called
    return len(variables) >= 2 and any(isinstance(n, (ast.BinOp, ast.Call)) for n in nodes)


def packet(text, cut, item, stopped):
    if item["dataset"] == "mmlupro":
        return stage_stop.packet(text, cut, item["stage_schema"]["variables"], stopped)
    schema = item["stage_schema"]
    if not text.strip() or "<|" in text or "\ufffd" in text or EXPLICIT.search(text):
        return "", "empty_invalid_or_answer_claim"
    if schema["mode"] == "story" and any(
        choice_pattern(s).search(text) for s in schema["locations"]
    ):
        return "", "candidate_location_named"
    if cut == "fixed":
        return stage_stop.packet(text, cut, [], stopped)
    if not stopped:
        return "", "no_completed_marker"
    pattern = r"\s*([^<>]+?)\s*</plan>"
    if cut == "relation":
        pattern += r"\s*<relation>\s*([^<>]+?)\s*</relation>"
    m = re.fullmatch(pattern + r"\s*", text, re.S)
    if not m:
        return "", "invalid_block_order_or_trailing_text"
    plan = m[1].strip()
    if not 4 <= len(plan.split()) <= 55 or "=" in plan or not ACTION.search(plan):
        return "", "invalid_method_sentence"
    if schema["mode"] == "math" and re.search(r"\d", plan):
        return "", "numeric_value_in_method"
    if cut == "plan":
        return plan, "accepted"
    relation = m[2].strip()
    if schema["mode"] == "math" and not symbolic_step(relation):
        return "", "invalid_intermediate_equation"
    if schema["mode"] == "story":
        cites = {int(n) for n in re.findall(r"\bS(\d+)\b", relation, re.I)}
        if (
            len(cites) < 2
            or min(cites) < 1
            or max(cites) > schema["sentences"]
            or len(relation.split()) < 6
        ):
            return "", "invalid_story_evidence"
    return plan + "\n" + relation, "accepted"


def verify_input(name, items, meta):
    repo, rev, split, file_sha = SOURCES[name]
    src = meta.get("source", {})
    if (
        len(items) != COUNTS[name]
        or digest(items) != FROZEN.get(name)
        or (src.get("repo"), src.get("revision"), src.get("split"), src.get("source_sha256"))
        != (repo, rev, split, file_sha)
    ):
        raise ValueError(f"Frozen items or source provenance mismatch for {name}")
    if name == "aime2025":
        validate_source_metadata(src)
