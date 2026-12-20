"""Offline exposure judgment: candidate export and conditional accuracy.

The online run stops at the v6 detector. Its output is evidence, never a verdict:
a human or Claude judges each candidate offline, and only those judgments define
the exclusion sets used for P(correct | transferred trace did not expose gold).
"""

from __future__ import annotations

import json
import re
import statistics
from collections import defaultdict
from pathlib import Path

from .core import atomic_json, digest, read_json
from .exposure import DETECTOR_VERSION, exposure_audit
from .plan import FREE_GENERATION, FREE_GENERATION_CONDITIONS
from .report import group_key

CANDIDATE_SCHEMA_VERSION = 1
JUDGMENTS = ("exposed", "not_exposed", "ambiguous")
# Conditions whose receiver saw a transferred (closed) trace prefix.
TRANSFER_CONDITIONS = ("handoff", "self", "online_handoff", *FREE_GENERATION, "online_handoff_fg")
SENTENCE_END = re.compile(r"(?<=[.!?])\s+|\n+")
CONTEXT_CAP = 800


def _sentences(text):
    """Character spans of sentences; separators belong to no sentence."""
    spans, start = [], 0
    for match in SENTENCE_END.finditer(text):
        if match.start() > start:
            spans.append((start, match.start()))
        start = match.end()
    if start < len(text):
        spans.append((start, len(text)))
    return spans


def evidence_context(text, start, end):
    """The sentence(s) holding the span plus one whole sentence on each side."""
    spans = _sentences(text)
    first = next((i for i, (a, b) in enumerate(spans) if a <= start < b), None)
    last = next((i for i, (a, b) in enumerate(spans) if a < end <= b), None)
    first = max(0, (first if first is not None else 0) - 1)
    last = min(len(spans) - 1, (last if last is not None else len(spans) - 1) + 1)
    before = text[spans[first][0]:start] if spans else ""
    after = text[end:spans[last][1]] if spans else ""
    return {
        "context_before": before[-CONTEXT_CAP:],
        "context_after": after[:CONTEXT_CAP],
        "context_truncated": len(before) > CONTEXT_CAP or len(after) > CONTEXT_CAP,
    }


def _prefix_text(row):
    prefix = row.get("prefix")
    if isinstance(prefix, dict):
        return prefix.get("text")
    return prefix


def _items(directory):
    snapshot = directory / "data_snapshot.json"
    if not snapshot.exists():
        return {}
    return {item["id"]: item for item in read_json(snapshot)["items"]}


def load_records(directory):
    directory = Path(directory)
    manifest = read_json(directory / "manifest.json")
    rows = [read_json(p) for p in sorted((directory / "records").glob("*.json"))]
    if any(r["fingerprint"] != manifest["fingerprint"] for r in rows):
        raise ValueError("다른 실행의 기록이 섞였습니다")
    return manifest, rows


def record_exposure(row, items):
    """Return (gold, kind, exposure, source) for a transferred-trace record.

    Records written by this version carry gold, kind and the full detector
    output. Older records are completed from the data snapshot and re-detected
    with the unchanged v6 detector; the source field says which happened.
    """
    item = items.get(row["item_id"], {})
    gold = row.get("gold", item.get("answer"))
    kind = row.get("kind", item.get("kind"))
    text = _prefix_text(row)
    if text is None:
        return gold, kind, None, "no_transferred_prefix"
    if gold is None or kind is None:
        raise ValueError(f"정답/문항 유형을 알 수 없습니다: {row['item_id']}")
    exposure = row.get("exposure")
    if exposure and exposure.get("detector_version") == DETECTOR_VERSION:
        return gold, kind, exposure, "record"
    return gold, kind, exposure_audit(text, gold, kind), f"recomputed_v{DETECTOR_VERSION}"


def candidate_id(row):
    """Free-generation records reuse the candidate of their force-answer pair.

    Offline pairs consume the very same saved donor cut, so one human judgment
    of that prefix applies to both receivers. Online FG regenerates its donor
    live, so its prefix is NOT guaranteed to equal the paired force record's:
    online_handoff_fg rows therefore keep their own candidate, and
    conditional_accuracy inherits the force verdict only when the two
    delivered prefix token ids are identical (see _force_prefix_index).
    """
    paired = FREE_GENERATION.get(row["condition"])
    return digest([paired, *row["key"][1:]] if paired else row["key"])


def _prefix_ids_digest(row):
    prefix = row.get("prefix")
    if isinstance(prefix, dict):
        ids = prefix.get("token_ids")
        if ids:
            return digest(ids)
    return None


def _force_prefix_index(rows):
    """Map (item, provider, receiver, seed, budget) -> (candidate_id, prefix
    digest) for online force rows, so an online FG row can inherit the force
    verdict when both receivers were handed the identical prefix."""
    index = {}
    for row in rows:
        if row["condition"] != "online_handoff":
            continue
        digest_value = _prefix_ids_digest(row)
        if digest_value is None:
            continue
        key = (row["item_id"], row["provider"], row["receiver"],
               row["seed"], row.get("budget"))
        index[key] = (candidate_id(row), digest_value)
    return index


def candidate_row(directory, row, items):
    gold, kind, exposure, source = record_exposure(row, items)
    if exposure is None or not (exposure["gold_surface_match"] or exposure["gold_selection_candidate"]):
        return None
    text = _prefix_text(row)
    evidence = [{**e, **evidence_context(text, e["start_char"], e["end_char"])}
                for e in exposure["evidence"]]
    evaluation = row.get("evaluation") or {}
    item = items.get(row["item_id"], {})
    return {
        "candidate_schema_version": CANDIDATE_SCHEMA_VERSION,
        "candidate_id": candidate_id(row),
        "record_path": f"records/{digest(row['key'])}.json",
        "key": row["key"],
        "item_id": row["item_id"],
        "dataset": row["dataset"],
        "condition": row["condition"],
        "provider": row.get("provider"),
        "receiver": row["receiver"],
        "direction": row.get("direction") or f"{row.get('provider')}->{row['receiver']}",
        "ratio": row.get("ratio"),
        "budget": row.get("budget"),
        "seed": row.get("seed"),
        "gold": gold,
        "kind": kind,
        "question": item.get("question"),
        "receiver_answer": evaluation.get("answer"),
        "receiver_correct": evaluation.get("correct"),
        "detector_version": exposure["detector_version"],
        "exposure_source": source,
        "gold_surface_match": exposure["gold_surface_match"],
        "gold_selection_candidate": exposure["gold_selection_candidate"],
        # Selection is stronger evidence than a mention, but neither is a verdict.
        "candidate_class": "selection_candidate" if exposure["gold_selection_candidate"]
        else "mention_only",
        "evidence": evidence,
        "prefix_chars": len(text),
        "prefix_text": text,
        "judgment": None,
        "judgment_note": None,
    }


def export_candidates(directory, output=None):
    directory = Path(directory)
    _, rows = load_records(directory)
    items = _items(directory)
    candidates, seen = [], set()
    # Force-answer rows first, so a free-generation row only adds a candidate when
    # its paired prefix has none (e.g. the force-answer request failed).
    for r in sorted((r for r in rows if r["condition"] in TRANSFER_CONDITIONS),
                    key=lambda r: r["condition"] in FREE_GENERATION_CONDITIONS):
        c = candidate_row(directory, r, items)
        if c is not None and c["candidate_id"] not in seen:
            seen.add(c["candidate_id"])
            candidates.append(c)
    candidates.sort(key=lambda c: (c["dataset"], c["condition"], str(c["provider"]),
                                   c["receiver"], str(c["ratio"]), str(c["budget"]),
                                   c["item_id"], str(c["seed"])))
    output = Path(output) if output else directory / "exposure_candidates.jsonl"
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8", newline="\n") as handle:
        for candidate in candidates:
            handle.write(json.dumps(candidate, ensure_ascii=False) + "\n")
    return {
        "output": str(output),
        "candidates": len(candidates),
        "selection_candidates": sum(c["candidate_class"] == "selection_candidate" for c in candidates),
        "mention_only": sum(c["candidate_class"] == "mention_only" for c in candidates),
        "recomputed": sum(c["exposure_source"] != "record" for c in candidates),
    }


def load_judgments(path):
    judgments = {}
    with Path(path).open(encoding="utf-8") as handle:
        for number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            label = row.get("judgment")
            if label is None:
                continue  # still pending; counted as such
            if label not in JUDGMENTS:
                raise ValueError(f"{path}:{number} 알 수 없는 판정: {label!r} (허용: {JUDGMENTS})")
            if row["candidate_id"] in judgments:
                raise ValueError(f"{path}:{number} 중복 판정: {row['candidate_id']}")
            judgments[row["candidate_id"]] = {"judgment": label, "note": row.get("judgment_note")}
    return judgments


def _mean_correct(records):
    if not records or any(r["evaluation"]["correct"] is None for r in records):
        return None
    return statistics.mean(bool(r["evaluation"]["correct"]) for r in records)


def conditional_accuracy(directory, judgments_path=None, output=None):
    """Per condition group: its own denominator and its own exclusion set."""
    directory = Path(directory)
    manifest, rows = load_records(directory)
    items = _items(directory)
    judgments = load_judgments(judgments_path) if judgments_path else {}
    force_prefix = _force_prefix_index(rows)
    groups = defaultdict(list)
    for row in rows:
        groups[group_key(row)].append(row)
    candidate_ids, ambiguous, result_groups = set(), [], []
    for key in sorted(groups, key=lambda k: tuple(str(x) for x in k)):
        records = groups[key]
        dataset, condition, provider, receiver, ratio, budget = key
        base = {"dataset": dataset, "condition": condition, "provider": provider,
                "receiver": receiver, "ratio": ratio, "budget": budget,
                "n_records": len(records), "accuracy_all": _mean_correct(records)}
        if condition not in TRANSFER_CONDITIONS:
            # Solo rows never receive a trace, so they have no exposure flag and
            # their exclusion set is empty by construction, not by judgment.
            result_groups.append({**base, "exposure_applicable": False,
                                  "exclusion_set": "structurally_empty_no_transferred_trace",
                                  "conditional_accuracy": None})
            continue
        counts = defaultdict(int)
        exposed, ambiguous_ids, pending = set(), set(), []
        for row in records:
            gold, kind, exposure, _ = record_exposure(row, items)
            if exposure is None:
                counts["no_transferred_prefix"] += 1
                continue
            if not (exposure["gold_surface_match"] or exposure["gold_selection_candidate"]):
                continue
            cid = candidate_id(row)
            candidate_ids.add(cid)
            counts["selection_candidates" if exposure["gold_selection_candidate"] else "mention_only"] += 1
            verdict = judgments.get(cid)
            if verdict is None and condition == "online_handoff_fg":
                # No judgment of this FG prefix itself: inherit the paired
                # force verdict only when the delivered prefixes are the
                # identical token sequence.
                paired = force_prefix.get(
                    (row["item_id"], provider, receiver, row["seed"], budget))
                if paired is not None and paired[1] == _prefix_ids_digest(row):
                    verdict = judgments.get(paired[0])
            if verdict is None:
                pending.append(cid)
            elif verdict["judgment"] == "exposed":
                exposed.add(cid)
            elif verdict["judgment"] == "ambiguous":
                ambiguous_ids.add(cid)
                ambiguous.append({"candidate_id": cid, "item_id": row["item_id"],
                                  "condition": condition, "provider": provider,
                                  "receiver": receiver, "ratio": ratio, "budget": budget,
                                  "note": verdict["note"]})
        kept = [r for r in records if candidate_id(r) not in exposed]
        kept_strict = [r for r in kept if candidate_id(r) not in ambiguous_ids]
        complete = not pending
        result_groups.append({
            **base,
            "exposure_applicable": True,
            "exclusion_set": "judged_exposed" if complete else "pending_judgment",
            "candidates": counts["selection_candidates"] + counts["mention_only"],
            "selection_candidates": counts["selection_candidates"],
            "mention_only_candidates": counts["mention_only"],
            "no_transferred_prefix": counts["no_transferred_prefix"],
            "judged_exposed": len(exposed),
            "judged_ambiguous": len(ambiguous_ids),
            "pending_judgments": len(pending),
            "conditional_n": len(kept),
            "conditional_accuracy": _mean_correct(kept) if complete else None,
            "conditional_n_excluding_ambiguous": len(kept_strict),
            "conditional_accuracy_excluding_ambiguous": _mean_correct(kept_strict) if complete else None,
        })
    unknown = sorted(set(judgments) - candidate_ids)
    if unknown:
        raise ValueError(f"후보가 아닌 기록에 대한 판정이 있습니다: {unknown[:5]}")
    result = {
        "conditional_schema_version": 1,
        "detector_version": DETECTOR_VERSION,
        "fingerprint": manifest["fingerprint"],
        "definition": "P(correct | transferred trace not judged to expose gold), per group, "
                      "own denominator; invalid_source records stay in the denominator as incorrect",
        "judgments_file": str(judgments_path) if judgments_path else None,
        "groups": result_groups,
        "ambiguous": ambiguous,
    }
    atomic_json(Path(output) if output else directory / "conditional_accuracy.json", result)
    return result
