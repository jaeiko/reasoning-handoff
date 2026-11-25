"""Review answer exposure and compare matched direct-answer prompts."""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from .controlled import TRANSITION_MODES, IntegrityError, Journal, audit, case, verify
from .core import atomic_json, digest

GROUP_FIELDS = ("dataset", "kind", "provider", "receiver", "ratio", "donor_budget")


def pairs(plan, journal):
    tag, instructed = TRANSITION_MODES
    for condition in plan["cases"]:
        if condition.get("answer_transition") == tag:
            peer = {**condition, "answer_transition": instructed}
            yield condition, journal.get(condition), journal.get(peer)


def matching_transfer(a, b):
    """Verify source identity before attributing a change to the wording."""
    if a is None or b is None:
        return "pair_missing_record"
    if not a.get("transferred_text") or not b.get("transferred_text"):
        return "transfer_unavailable"
    if a["transferred_text"] != b["transferred_text"] or a["prefix"] != b["prefix"]:
        return "different_source_trace"
    if a["condition"]["kind"] == "online":
        if a["donor_thought"]["ids"] != b["donor_thought"]["ids"]:
            return "different_source_trace"
    elif a["source_reference"] != b["source_reference"]:
        return "different_source_trace"
    return "matched"


def verified_run(directory):
    plan, config, items = verify(directory)
    b_only = config.get("offline_b_only", False)
    if not config.get("transition_ab") and not b_only:
        raise ValueError("전환 문장 비교로 만든 실행이 필요합니다")
    checked = audit(directory)
    if not checked["integrity_ok"]:
        raise IntegrityError("실제 프롬프트와 전달 원문 검수가 실패했습니다")
    return plan, {i["id"]: i for i in items}, Journal(directory, plan, "transformers"), b_only


def review_cases(plan, journal, b_only):
    if b_only:
        for condition in plan["cases"]:
            if condition.get("answer_transition") != "stop_instruction":
                continue
            row = journal.get(condition)
            status = "pair_missing_record" if row is None else "transfer_unavailable"
            if row and row.get("transferred_text"):
                status = "matched"
            yield condition, {"stop_instruction": row}, status
    else:
        for condition, a, b in pairs(plan, journal):
            yield condition, {"tag_only": a, "stop_instruction": b}, matching_transfer(a, b)


def review_template(directory, output):
    plan, index, journal, b_only = verified_run(directory)
    seen = set()
    with Path(output).open("x", encoding="utf-8") as handle:
        for condition, rows, status in review_cases(plan, journal, b_only):
            if status != "matched":
                continue
            b = rows["stop_instruction"]
            item = index[condition["item_id"]]
            prefix = b["transferred_text"]
            key = digest([item["id"], prefix])
            if key in seen:
                continue
            seen.add(key)
            review = {"protocol": plan["fingerprint"], "review_key": key, "item_id": item["id"],
                      "question": item["question"], "gold": item["answer"], "transferred_text": prefix,
                      "automatic_candidates": b["exposure"]["evidence"], "decision": None, "reason": ""}
            handle.write(json.dumps(review, ensure_ascii=False) + "\n")
    return len(seen)


def load_reviews(path, fingerprint, index):
    if path is None:
        return {}
    labels = {}
    with Path(path).open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            item = index.get(row["item_id"])
            key = digest([row["item_id"], row["transferred_text"]])
            if (item is None or row["question"] != item["question"] or row["gold"] != item["answer"]
                    or row["protocol"] != fingerprint or row["review_key"] != key or key in labels
                    or row["decision"] not in (None, "clean", "exposed", "uncertain")
                    or not isinstance(row["reason"], str)
                    or row["decision"] and not row["reason"].strip()):
                raise IntegrityError("정답 노출 검토의 출처 또는 판정 근거가 잘못되었습니다")
            labels[key] = row["decision"] or "not_reviewed"
    return labels


def add_measurement(totals, row):
    if row is None:
        totals["missing_record"] += 1
        return
    completed = row["status"] == "completed"
    totals["completed"] += completed
    totals["valid_prediction_correct"] += row.get("answer_evaluation", {}).get("correct") is True
    totals["protocol_correct"] += row["evaluation"].get("correct") is True
    totals["correct_among_completed"] += completed and row["evaluation"].get("correct") is True
    cost = row["cost"]
    if cost["metrics_complete"]:
        totals["known_cost"] += 1
        totals["total_tokens"] += cost["input_tokens"] + cost["output_tokens"]
        totals["total_input_tokens"] += cost["input_tokens"]
        totals["total_output_tokens"] += cost["output_tokens"]
        if cost["request_seconds"] is not None:
            totals["timed"] += 1
            totals["total_request_seconds"] += cost["request_seconds"]


def metrics(totals, n):
    if not n:
        return None
    return {"denominator": n, "missing_record": totals["missing_record"],
            "completed": totals["completed"], "protocol_correct": totals["protocol_correct"],
            "valid_prediction_correct": totals["valid_prediction_correct"],
            "known_cost": totals["known_cost"], "timed": totals["timed"],
            "pipeline_success_rate": totals["protocol_correct"] / n if not totals["missing_record"] else None,
            "accuracy_among_completed": (totals["correct_among_completed"] / totals["completed"]
                                         if totals["completed"] else None),
            "mean_total_tokens": totals["total_tokens"] / n if totals["known_cost"] == n else None,
            "mean_input_tokens": totals["total_input_tokens"] / n if totals["known_cost"] == n else None,
            "mean_output_tokens": totals["total_output_tokens"] / n if totals["known_cost"] == n else None,
            "mean_request_seconds": totals["total_request_seconds"] / n if totals["timed"] == n else None}


def report(directory, review=None):
    plan, index, journal, b_only = verified_run(directory)
    labels = load_reviews(review, plan["fingerprint"], index)
    has_nothinking = any(c["kind"] == "solo_nothinking" for c in plan["cases"])
    seen = set()
    counts, measurements = defaultdict(Counter), defaultdict(lambda: defaultdict(Counter))
    for condition, rows, match in review_cases(plan, journal, b_only):
        group = tuple(condition[k] for k in GROUP_FIELDS)
        counts[group]["planned_pairs"] += 1
        if match != "matched":
            counts[group][match] += 1
            continue
        key = digest([condition["item_id"], rows["stop_instruction"]["transferred_text"]])
        seen.add(key)
        label = labels.get(key, "not_reviewed")
        counts[group][label] += 1
        if label != "clean":
            continue
        item, seed, receiver = index[condition["item_id"]], condition["seed"], condition["receiver"]
        control_kind = "online_solo" if condition["kind"] == "online" else "solo"
        matched_budget = condition["donor_budget"] if control_kind == "online_solo" else "full"
        comparison = measurements[group]
        for mode, row in rows.items():
            add_measurement(comparison[mode], row)
        add_measurement(comparison["solo_full"], journal.get(case(item, seed, "solo", receiver, "full")))
        if control_kind == "online_solo":
            add_measurement(comparison["solo_same_cap"], journal.get(case(item, seed, control_kind, receiver,
                                                                        matched_budget)))
        if has_nothinking or (control_kind == "solo" and not b_only):
            add_measurement(comparison["solo_no_thinking"], journal.get(case(item, seed, "solo", receiver, 0)))
        if has_nothinking:
            add_measurement(comparison["solo_nothinking_prefill"],
                            journal.get(case(item, seed, "solo_nothinking", receiver, 0)))
    if labels.keys() - seen:
        raise IntegrityError("검토 목록에 이 실행의 일치하는 전달 문장이 아닌 항목이 있습니다")
    result = {"protocol": plan["fingerprint"], "code_revision": plan["code_revision"],
              "purpose": plan["purpose"], "source_results": plan["source_results"],
              "scope": ("manually_reviewed_b_vs_solo; full planned groups and failures in summary.json"
                        if b_only else "manually_reviewed_clean_pairs; full planned groups and failures in summary.json"),
              "repeated_seeds_are_not_independent_questions": True,
              "no_automatic_research_success_claim": True,
              "groups": [{"condition": dict(zip(GROUP_FIELDS, group)), "counts": dict(tally),
                          "review_complete": not (tally["pair_missing_record"] or tally["not_reviewed"]),
                          "clean_only": {mode: metrics(data, tally["clean"])
                                         for mode, data in measurements[group].items()}}
                         for group, tally in counts.items()]}
    if b_only:
        result["b_vs_solo_time_origin"] = "same_run"
    else:
        result["tag_only_vs_stop_instruction_time_origin"] = (
            "tag_only_reference_run;stop_instruction_current_run"
            if plan.get("control_reference", {}).get("tag_only_rows") else "same_run")
    atomic_json(Path(directory) / "transition_summary.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("review-template")
    p.add_argument("directory")
    p.add_argument("output")
    p = sub.add_parser("report")
    p.add_argument("directory")
    p.add_argument("--review")
    args = parser.parse_args()
    if args.command == "review-template":
        print(json.dumps({"unique_transfers_to_review": review_template(args.directory, args.output)}))
    else:
        result = report(args.directory, args.review)
        print(json.dumps({"protocol": result["protocol"], "groups": len(result["groups"])}))


if __name__ == "__main__":
    main()
