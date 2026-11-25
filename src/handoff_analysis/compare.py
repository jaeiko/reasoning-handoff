"""Compare audited conditions on identical questions and receiver repetitions."""
from __future__ import annotations

import argparse
import json
import math
import statistics
from collections import Counter, defaultdict
from pathlib import Path

from handoff import controlled
from handoff.audit import audit_run, trace_from_raw
from handoff.core import ModelSpec, digest, evaluate_output, read_json
from handoff.data import load_items
from handoff.exposure import DETECTOR_VERSION, exposure_audit
from handoff.report import paired_comparison
from handoff.transition import load_reviews, matching_transfer


def conditions(cases):
    groups = defaultdict(dict)
    for case in cases:
        descriptor = {k: v for k, v in case.items() if k not in ("key", "item_id", "seed", "control_item_id")}
        cell = groups[tuple(sorted(descriptor.items()))]
        pair = (case["item_id"], case["seed"])
        if pair in cell:
            raise ValueError("조건에 같은 문항과 seed가 중복됐습니다")
        cell[pair] = case
    return groups


def select(groups, selectors):
    selected = []
    for selector in selectors:
        if not isinstance(selector, dict) or not selector:
            raise ValueError("각 조건은 하나의 조건 그룹을 지정하는 JSON 객체여야 합니다")
        if any(isinstance(value, (list, dict, bool)) for value in selector.values()):
            raise ValueError("조건 값에는 문자열, 숫자 또는 null이 필요합니다")
        matches = [key for key in groups if selector.items() <= set(key)]
        if len(matches) != 1 or matches[0] in selected:
            raise ValueError(f"각 조건은 고유한 그룹 하나와 일치해야 합니다: {selector} ({len(matches)}개)")
        selected.append(matches[0])
    if len(selected) < 2:
        raise ValueError("기준 조건을 맨 앞에 두고 두 조건 이상 지정하세요")
    pairs = set(groups[selected[0]])
    if any(set(groups[key]) != pairs for key in selected[1:]):
        raise ValueError("선택한 조건의 계획 문항·seed 집합이 다릅니다")
    return selected


def outcome(row, item, spec):
    """Classify each planned case once, recomputing strict legacy grades from raw output."""
    if row is None:
        return "missing"
    status = row["status"]
    if row.get("reason") == "donor_early_stop" or (
        row.get("condition") == "online_handoff" and row.get("donor_trace_status") == "partial"
        and (row.get("donor_generation") or {}).get("finish_reason") in ("eos", "stop")
    ):
        return "donor_early_stop"
    if status == "invalid_source":
        return "receiver_context_limit" if row.get("reason") == "receiver_context_limit" else "invalid_source"
    if status == "unavailable":
        return ("context_limit" if row.get("error", {}).get("type") == "ContextBudgetError"
                else "source_unavailable")
    if status not in ("completed", "quality_failure"):
        return status
    if isinstance(row["condition"], dict):
        stages = [s for s in row["stages"] if s["name"] == "receiver_solve"]
        if len(stages) != 1:
            raise ValueError("수신 실행의 생성 기록이 누락되거나 중복됐습니다")
        generation = stages[0]["generation"]
        grade = row["answer_evaluation"]
        if "receiver:full_thinking_limit" in row["quality_flags"]:
            return "receiver_length_limit"
    else:
        generation = row["generation"]
        raw = generation["raw_text"]
        thinking = row["receiver_thinking"]
        if thinking:
            _, raw = trace_from_raw(raw, row["prompt"], spec, allow_empty=True)
            if raw is None:
                return ("receiver_length_limit" if generation.get("finish_reason") == "length"
                        else "unclosed_receiver_trace")
        grade = evaluate_output({**generation, "answer_raw_text": raw}, item, not thinking, strict=True)
    if generation["finish_reason"] == "length":
        return "receiver_length_limit"
    if not grade["output_contract_valid"]:
        return "invalid_answer"
    if status == "quality_failure":
        return "quality_failure"
    if grade["correct"] is None:
        return "ungraded"
    return "correct" if grade["correct"] else "incorrect"


def stability(group, item_ids, seeds):
    per_item = {}
    for item in sorted(item_ids):
        draws = [group[item, seed] for seed in seeds]
        if len({r["prefix_digest"] for r in draws}) != 1:
            raise ValueError("수신 반복 사이에서 고정 prefix가 바뀌었습니다")
        answers = Counter(r["answer"] for r in draws)
        n = len(draws)
        entropy = -sum((k / n) * math.log2(k / n) for k in answers.values())
        per_item[item] = {"histogram": dict(answers), "entropy_bits": entropy,
                          "agreement": max(answers.values()) / n}
    return {"per_item": per_item,
            "mean_entropy_bits": statistics.mean(v["entropy_bits"] for v in per_item.values())}


def sum_known(*parts):
    return sum(parts) if all(part is not None for part in parts) else None


def case_cost(row, get):
    if isinstance(row["condition"], dict):
        cost = row["cost"]
        return {key: cost.get(key) if cost["metrics_complete"] else None for key in (
            "input_tokens", "output_tokens", "observed_pipeline_seconds")}
    condition = row["condition"]
    receiver = row["generation"]
    generations = [receiver]
    if condition in ("handoff", "self"):
        source = get({"key": ["solo_on", row["item_id"], row["provider"], row["seed"]]})
        generations.append(source["generation"])
        # A rebuilt cut has its original generation's timing but no new cut timing.
        cut_times = {} if source.get("generation_origin") else source.get("cut_processing_seconds")
        seconds = sum_known(source.get("solo_request_seconds"), source.get("trace_parse_seconds"),
                            (cut_times or {}).get(str(row["ratio"])),
                            row.get("handoff_processing_seconds"), row.get("receiver_request_seconds"))
    elif condition.startswith("online_"):
        if condition == "online_handoff":
            generations.append(row["donor_generation"])
        seconds = row.get("online_end_to_end_seconds")
    else:
        seconds = row.get("solo_request_seconds")
    return {"observed_pipeline_seconds": seconds,
            **{k: sum_known(*(g.get(k) for g in generations)) for k in ("input_tokens", "output_tokens")}}


def cohort_cost(group, pairs, complete):
    rows = [group[pair].get("cost", {}) for pair in pairs]
    out = {"n_item_seeds": len(rows)}
    for metric in ("input_tokens", "output_tokens", "observed_pipeline_seconds"):
        values = [r[metric] for r in rows if r.get(metric) is not None]
        out[metric + "_n"] = len(values)
        out["mean_" + metric] = statistics.mean(values) if complete and rows and len(values) == len(rows) else None
    out["mean_total_tokens"] = sum_known(out["mean_input_tokens"], out["mean_output_tokens"])
    return out


def difference(current, baseline, seeds, item_groups):
    stats = paired_comparison(current, baseline, seeds, item_groups=item_groups)
    if stats:
        # These counts describe the input to paired_comparison. The parent table
        # carries actual exclusion reasons for the original multi-arm cohort.
        stats.pop("excluded_exposed_questions")
        stats.pop("excluded_incomplete_questions")
        changes = {"gained": [], "lost": []}
        for r in current:
            pair = (r["item_id"], r["seed"])
            before = baseline[pair]["evaluation"]["correct"]
            after = r["evaluation"]["correct"]
            if before != after:
                changes["gained" if after else "lost"].append({"item_id": pair[0], "seed": pair[1]})
        stats["changed_answers"] = changes
    return stats


def common_table(groups, planned_pairs, policies, seeds, item_groups, fixed_prefix=False):
    items = {item for item, _ in planned_pairs}
    complete = all(r["outcome"] != "missing" for group in groups for r in group.values())
    results = {}
    for policy in policies:
        reasons = defaultdict(set)
        for group in groups:
            for (item, _), record in group.items():
                reason = record["outcome"]
                if reason not in ("correct", "incorrect"):
                    reasons[item].add(reason)
                if record.get("pair_issue"):
                    reasons[item].add(record["pair_issue"])
                if record.get(policy):
                    reasons[item].add(record[policy])
        kept = items - reasons.keys()
        # A partial plan must not appear to be a completed comparison of an easier cohort.
        counts = Counter(label for labels in reasons.values() for label in labels)
        rows = []
        for group in groups:
            rows.append([{"item_id": i, "seed": s, "evaluation": {"correct": group[i, s]["outcome"] == "correct"}}
                         for i, s in sorted(planned_pairs) if i in kept])
        baseline = {(r["item_id"], r["seed"]): r for r in rows[0]}
        results[policy] = {
            "complete": complete, "n_questions": len(kept), "n_item_seeds": len(baseline),
            "included_item_ids": sorted(kept), "excluded_questions_by_reason": dict(counts),
            "excluded_item_reasons": {i: sorted(labels) for i, labels in sorted(reasons.items())},
            "cost_by_group": [cohort_cost(group, baseline.keys(), complete) for group in groups],
            "accuracy_by_group": [statistics.mean(r["evaluation"]["correct"] for r in current)
                                  if current and complete else None for current in rows],
            "paired_vs_first": [difference(current, baseline, seeds, item_groups)
                                if complete else None for current in rows[1:]],
        }
        if fixed_prefix and complete and kept:
            summaries = [stability(g, kept, sorted(seeds)) for g in groups]
            results[policy]["stability_by_group"] = summaries
            first = summaries[0]["mean_entropy_bits"]
            results[policy]["entropy_difference_vs_first_bits"] = [
                g["mean_entropy_bits"] - first for g in summaries[1:]]
    return results


def compare(directory, selectors, *, review=None, template=None, data=None, allow_synthetic=False):
    directory = Path(directory)
    v4 = (directory / "protocol.json").is_file()
    if v4:
        plan, config, items = controlled.verify(directory)
        cases = plan["cases"]
        get = controlled.Journal(directory, plan, "transformers").get
        checked = controlled.audit(directory)
    else:
        plan = read_json(directory / "manifest.json")
        config = plan["config"]
        checked = audit_run(directory, data_path=data, require_complete=False)
        cases = read_json(directory / "plan.json")["cases"].values()
        items = load_items(data) if data else read_json(directory / "data_snapshot.json")["items"]

        def get(case):
            file = directory / "records" / (digest(case["key"]) + ".json")
            return read_json(file) if file.exists() else None

    if not checked["integrity_ok"]:
        raise ValueError("원기록 감사 실패. 실행 폴더의 audit.json을 확인하세요")
    groups = conditions(cases)
    if not selectors:
        if review or template:
            raise ValueError("검토 파일을 사용하려면 비교 조건을 지정하세요")
        return {"available_groups": [dict(key) for key in groups]}
    selected = select(groups, selectors)
    index = {i["id"]: i for i in items}
    fingerprint = plan["fingerprint"]
    labels = load_reviews(review, fingerprint, index)
    summaries, samples = [], []
    candidates = {}
    synthetic = plan.get("synthetic", False)
    pairs = set(groups[selected[0]])
    seeds = set(config["seeds"])
    if dict(selected[0]).get("kind") == "pilot_source":
        seeds = {config["pilot_donor_seed"]}
    planned_items = {i for i, _ in pairs}
    if pairs != {(item, seed) for item in planned_items for seed in seeds}:
        raise ValueError("비교할 조건의 계획에 문항별 반복이 빠져 있습니다")
    if v4 and (directory / "execution.json").is_file():
        synthetic = read_json(directory / "execution.json")["environment"]["backend"] == "mock"
    for key in selected:
        sample, ratios, statuses, failure_reasons = {}, [], Counter(), Counter()
        pipeline_scores = []
        for pair, case in groups[key].items():
            row = get(case)
            item = index[case["item_id"]]
            spec = None if v4 else ModelSpec(**plan["models"][case["receiver"]])
            category = outcome(row, item, spec)
            statuses[category] += 1
            record = {"outcome": category}
            sample[pair] = record
            if row is None:
                continue
            synthetic |= row.get("backend") == "mock"
            pipeline_scores.append(row["evaluation"]["correct"])
            if category not in ("correct", "incorrect"):
                reasons = row.get("quality_flags") or [row.get("reason") or
                                                       (row.get("error") or {}).get("message") or category]
                failure_reasons.update(reasons)
            if category in ("correct", "incorrect"):
                record["cost"] = case_cost(row, get)
            prefix = row.get("transferred_text") if v4 else (row.get("prefix") or {}).get("text")
            if v4 and "pilot_donor_seed" in config:
                record["prefix_digest"] = digest(prefix)
                record["answer"] = row.get("answer_evaluation", {}).get("answer")
            cut = row.get("prefix") or {}
            if case.get("ratio") is not None and cut:
                ratios.append(cut["tokens"] / cut["full_tokens"])
            if not prefix:
                continue
            review_key = digest([item["id"], prefix])
            audit = exposure_audit(prefix, item["answer"], item["kind"])
            if audit["gold_surface_match"]:
                record["surface"] = "gold_surface_match"
            if audit["gold_selection_candidate"]:
                record["selection"] = "gold_selection_candidate"
            decision = labels.get(review_key, "not_reviewed")
            if decision != "clean":
                record["reviewed_clean"] = decision
            if template and review_key not in candidates:
                candidates[review_key] = {"protocol": fingerprint, "review_key": review_key,
                                          "item_id": item["id"], "question": item["question"],
                                          "gold": item["answer"], "transferred_text": prefix,
                                          "automatic_candidates": audit["evidence"],
                                          "decision": None, "reason": ""}
        samples.append(sample)
        valid_n = statuses["correct"] + statuses["incorrect"]
        graded = all(index[i]["kind"] != "olympiad" for i, _ in sample)
        descriptor = dict(key)
        kind = descriptor.get("kind") or descriptor["condition"]
        if kind.startswith("online"):
            timing = "online_observed_pipeline" if v4 else "online_end_to_end"
        elif descriptor.get("provider"):
            timing = "sum_of_separate_source_and_receiver_pipelines"
        else:
            timing = "solo_observed_pipeline" if v4 else "solo_request"
        summaries.append({
            "condition": descriptor, "time_scope": timing,
            "planned": len(sample), "outcome_counts": dict(statuses),
            "failure_reason_counts": dict(failure_reasons),
            "strict_pipeline_accuracy": statuses["correct"] / len(sample)
            if graded and not statuses["missing"] else None,
            "valid_answer_n": valid_n,
            "within_group_valid_accuracy": statuses["correct"] / valid_n
            if valid_n and not statuses["missing"] else None,
            "recorded_pipeline_accuracy": statistics.mean(pipeline_scores)
            if len(pipeline_scores) == len(sample) and None not in pipeline_scores else None,
            "actual_ratio": {"n": len(ratios), "min": min(ratios), "median": statistics.median(ratios),
                             "mean": statistics.mean(ratios), "max": max(ratios)} if ratios else None,
        })
    # A/B changes only the transition. Follow the same source-equality check as
    # the original transition report, including cases with independently run online donors.
    for pos, key in enumerate(selected):
        a = dict(key)
        if a.get("answer_transition") != "tag_only":
            continue
        peer = tuple(sorted({**a, "answer_transition": "stop_instruction"}.items()))
        if peer in selected:
            for pair in pairs:
                match = matching_transfer(get(groups[key][pair]), get(groups[peer][pair]))
                if match != "matched":
                    samples[pos][pair]["pair_issue"] = match
    if synthetic and not allow_synthetic:
        raise ValueError("모의 실행 비교는 --allow-synthetic으로 명시하세요")
    if template:
        with Path(template).open("x", encoding="utf-8") as f:
            for entry in candidates.values():
                f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    policies = ["valid", "reviewed_clean", "surface"]
    if all(index[i]["kind"] == "choice" for i, _ in pairs):
        policies.append("selection")
    clusters = {i: index[i]["puzzle_group_id"] for i, _ in pairs if index[i].get("puzzle_group_id")}
    tables = common_table(samples, pairs, policies, seeds, clusters,
                          fixed_prefix="pilot_donor_seed" in config and len(seeds) > 1)
    return {"comparison_schema_version": 2, "analysis_detector_version": DETECTOR_VERSION,
            "protocol": fingerprint, "code_digest": plan.get("code_digest"),
            "prompt_version": 3 if v4 else config.get("prompt_version", 1),
            "protocol_family": "controlled_v4" if v4 else "legacy", "synthetic": synthetic,
            "planned_seeds": sorted(seeds), "groups": summaries, "primary_comparison": "reviewed_clean",
            "common_cohorts": tables}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory")
    parser.add_argument("--group", type=json.loads, action="append", default=[],
                        help="조건 하나를 특정하는 JSON. 첫 조건을 기준선으로 사용")
    parser.add_argument("--review", help="문항과 prefix별 검수 결과 JSONL")
    parser.add_argument("--export-review", help="검수할 prefix를 새 JSONL에 저장")
    parser.add_argument("--data", help="스냅샷이 없는 구 실행의 원본 JSONL")
    parser.add_argument("--allow-synthetic", action="store_true")
    args = parser.parse_args(argv)
    result = compare(args.directory, args.group, review=args.review, template=args.export_review,
                     data=args.data, allow_synthetic=args.allow_synthetic)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
