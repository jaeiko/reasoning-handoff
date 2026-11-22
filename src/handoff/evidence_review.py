"""Frozen MMLU-Pro pilot sampling and paired answer-exposure review."""
from __future__ import annotations

import argparse
import json
import random
import tempfile
from collections import Counter
from pathlib import Path

from .controlled import INPUT_DIGESTS, IntegrityError, Journal, audit, prepare, verify
from .core import atomic_json, digest, read_json
from .data import load_items
from .transition import add_measurement, load_reviews, metrics


CONDITIONS = {"online_solo": "solo_same_cap", "online": "fixed_cut", "online_evidence": "evidence_stop"}


def prepare_sample(items_path, config_path, directory, sample_size, sample_seed):
    items = load_items(items_path)
    if digest(items) != INPUT_DIGESTS["mmlupro"]:
        raise IntegrityError("기존 실험과 같은 MMLU-Pro validation 70문항이 필요합니다")
    if type(sample_size) is not int or not 1 <= sample_size <= len(items):
        raise ValueError("표본 크기는 검증 문항 수 이하의 양의 정수여야 합니다")
    config = read_json(config_path)
    if not config.get("evidence_pilot"):
        raise ValueError("중간 근거 실험 설정이 필요합니다")
    sample = random.Random(sample_seed).sample(items, sample_size)
    with tempfile.TemporaryDirectory() as staging:
        path = Path(staging)
        (path / "mmlupro.jsonl").write_text(
            "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in sample), encoding="utf-8"
        )
        atomic_json(path / "mmlupro.jsonl.meta.json", {
            "content_sha256": digest(sample), "reference_digest": digest(items),
            "selection_seed": sample_seed, "selection": "uniform_without_replacement",
            "item_ids": [i["id"] for i in sample],
        })
        return prepare(path, config_path, directory, datasets=["mmlupro"],
                       counts={"mmlupro": sample_size}, purpose="canary")


def reviewed_run(directory):
    plan, config, items = verify(directory)
    if not config.get("evidence_pilot"):
        raise ValueError("중간 근거 실험 기록이 필요합니다")
    result = audit(directory)
    if not result["integrity_ok"] or not result["complete"]:
        raise IntegrityError("모든 계획 문항의 결과와 기록 검수가 필요합니다")
    journal = Journal(directory, plan, "transformers")
    rows = [journal.get(condition) for condition in plan["cases"]]
    index = {item["id"]: item for item in items}
    reviews = {}
    for row in rows:
        if prefix := row.get("transferred_text"):
            item = index[row["condition"]["item_id"]]
            key = digest([item["id"], prefix])
            reviews[key] = {
                "protocol": plan["fingerprint"], "review_key": key, "item_id": item["id"],
                "question": item["question"], "gold": item["answer"], "transferred_text": prefix,
                "automatic_candidates": row["exposure"]["evidence"], "decision": None, "reason": "",
            }
    return plan, rows, index, reviews


def review_template(directory, output):
    _, _, _, reviews = reviewed_run(directory)
    with Path(output).open("x", encoding="utf-8") as handle:
        for row in reviews.values():
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    return len(reviews)


def cohort_metrics(rows, ids):
    output = {}
    for kind, name in CONDITIONS.items():
        matched = [r for r in rows if r["condition"]["item_id"] in ids and r["condition"]["kind"] == kind]
        totals = Counter()
        for row in matched:
            add_measurement(totals, row)
        output[name] = stats = metrics(totals, len(matched))
        if stats is None:
            continue
        wall_times = [r["cost"]["observed_pipeline_seconds"] for r in matched
                      if r["cost"]["metrics_complete"] and r["cost"]["observed_pipeline_seconds"] is not None]
        stats["mean_wall_seconds"] = sum(wall_times) / len(matched) if len(wall_times) == len(matched) else None
        stats["status_counts"] = dict(Counter(r["status"] for r in matched))
    return output


def paired_summary(directory, review_path):
    plan, rows, index, reviews = reviewed_run(directory)
    labels = load_reviews(review_path, plan["fingerprint"], index)
    if set(labels) != set(reviews) or "not_reviewed" in labels.values():
        raise IntegrityError("두 이식 조건에서 실제로 보낸 원문을 모두 판정해야 합니다")
    exposed = {reviews[key]["item_id"] for key, label in labels.items() if label == "exposed"}
    uncertain = {reviews[key]["item_id"] for key, label in labels.items() if label == "uncertain"}
    ids = set(index)
    result = {
        "protocol": plan["fingerprint"], "backend": rows[0]["backend"],
        "excluded_from_all_conditions": sorted(exposed), "uncertain_items": sorted(uncertain),
        "all_questions": cohort_metrics(rows, ids),
        "exclude_same_exposed_questions": cohort_metrics(rows, ids - exposed),
        "also_exclude_uncertain_questions": cohort_metrics(rows, ids - exposed - uncertain),
        "evidence_stops": sum(r["condition"]["kind"] == "online_evidence"
                              and r.get("donor_thought", {}).get("termination") == "evidence" for r in rows),
        "evidence_packets_sent": sum(r["condition"]["kind"] == "online_evidence"
                                     and bool(r.get("transferred_text")) for r in rows),
    }
    atomic_json(Path(directory) / "evidence_summary.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    sample = commands.add_parser("prepare")
    sample.add_argument("items")
    sample.add_argument("config")
    sample.add_argument("directory")
    sample.add_argument("--sample-size", type=int, default=8)
    sample.add_argument("--sample-seed", type=int, default=20261122)
    review = commands.add_parser("review-template")
    review.add_argument("directory")
    review.add_argument("output")
    report = commands.add_parser("summarize")
    report.add_argument("directory")
    report.add_argument("reviews")
    args = parser.parse_args()
    if args.command == "prepare":
        plan = prepare_sample(args.items, args.config, args.directory, args.sample_size, args.sample_seed)
        print(json.dumps({"cases": len(plan["cases"]), "protocol": plan["fingerprint"]}))
    elif args.command == "review-template":
        print(review_template(args.directory, args.output))
    else:
        print(json.dumps(paired_summary(args.directory, args.reviews), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
