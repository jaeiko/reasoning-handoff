from __future__ import annotations

import csv
import json
import math
import random
import statistics
from collections import defaultdict
from pathlib import Path

from .audit import audit_run, trace_from_raw
from .core import ModelSpec, atomic_json, digest, read_json
from .plan import FREE_GENERATION, OFFLINE_TRANSFER, ONLINE_FREE_GENERATION, planned_cases, solo_conditions

FG_PAIR_CONDITIONS = {**FREE_GENERATION, **ONLINE_FREE_GENERATION}


def paired_bootstrap(differences, repetitions=5000, seed=1729):
    """이미 문제별로 seed 평균을 낸 차이를 재표집한다."""
    if not differences:
        return None
    # 질문이 1개이면 재표집 CI는 무의미하다. mean·n_questions는 반환한다.
    if len(differences) < 2:
        return {
            "mean": statistics.mean(differences),
            "ci95": None,
            "n_questions": len(differences),
            "resampling_unit": "question",
            "repetitions": repetitions,
        }
    rng = random.Random(seed)
    values = sorted(
        statistics.mean(rng.choices(differences, k=len(differences))) for _ in range(repetitions)
    )
    return {
        "mean": statistics.mean(differences),
        "ci95": [values[int(0.025 * repetitions)], values[int(0.975 * repetitions)]],
        "n_questions": len(differences),
        "resampling_unit": "question",
        "repetitions": repetitions,
    }


def group_key(row):
    return (
        row["dataset"],
        row["condition"],
        row.get("provider"),
        row["receiver"],
        row.get("ratio"),
        row.get("budget"),
    )


def free_generation_summary(records):
    """Diagnostics that stay visible next to free-generation accuracy."""
    done = [r for r in records if r["status"] == "completed"]
    tokens = [r["continuation"]["tokens"] for r in done]
    return {
        "fg_completed": len(done),
        "fg_context_unavailable": sum(r.get("reason") == "receiver_context_limit" for r in records),
        "fg_natural_close": sum(r["continuation"]["natural_close"] for r in done),
        "fg_thought_cap_reached": sum(not r["continuation"]["natural_close"] for r in done),
        "fg_zero_additional_thought": sum(r["continuation"]["zero_additional_thought"] for r in done),
        "fg_mean_additional_thought_tokens": statistics.mean(tokens) if tokens else None,
        "fg_median_additional_thought_tokens": statistics.median(tokens) if tokens else None,
        "fg_max_additional_thought_tokens": max(tokens) if tokens else None,
    }


def _prefix_ids_digest(row):
    prefix = row.get("prefix")
    if isinstance(prefix, dict):
        ids = prefix.get("token_ids")
        if ids:
            return digest(ids)
    return None


def paired_comparison(records, baselines, seeds, excluded_item_ids=frozenset(), item_groups=None):
    """Report both accuracies and their paired difference on identical items/seeds."""
    paired = defaultdict(list)
    item_ids = {r["item_id"] for r in records}
    for current in records:
        if current["item_id"] in excluded_item_ids:
            continue
        before = baselines.get((current["item_id"], current["seed"]))
        if (
            before is None
            or before["evaluation"]["correct"] is None
            or current["evaluation"]["correct"] is None
        ):
            continue
        paired[current["item_id"]].append(
            (current["seed"], bool(before["evaluation"]["correct"]),
             bool(current["evaluation"]["correct"]))
        )
    complete_ids = [key for key, v in paired.items() if {seed for seed, _, _ in v} == seeds]
    complete = [paired[key] for key in complete_ids]
    stats = paired_bootstrap(
        [statistics.mean(int(b) - int(a) for _, a, b in pairs) for pairs in complete]
    )
    clustered = set(complete_ids).intersection(item_groups or {})
    if clustered and len(clustered) != len(complete_ids):
        raise ValueError("같은 비교 집합에 퍼즐 묶음 ID가 일부만 기록됐습니다")
    if stats and clustered:
        clusters = defaultdict(list)
        for item_id in complete_ids:
            clusters[item_groups[item_id]].append(statistics.mean(
                int(b) - int(a) for _, a, b in paired[item_id]))
        units = [(sum(values), len(values)) for values in clusters.values()]
        stats.update(resampling_unit="puzzle_group", n_puzzle_groups=len(units), ci95=None)
        if len(units) > 1:
            rng = random.Random(1729)
            samples = [rng.choices(units, k=len(units)) for _ in range(5000)]
            values = sorted(sum(v for v, _ in draw) / sum(n for _, n in draw) for draw in samples)
            stats["ci95"] = [values[125], values[4875]]
    if stats:
        transitions = defaultdict(int)
        for pairs in complete:
            for _, a, b in pairs:
                transitions[f"{int(a)}_to_{int(b)}"] += 1
        stats.update(
            baseline_accuracy=statistics.mean(
                statistics.mean(a for _, a, _ in pairs) for pairs in complete
            ),
            current_accuracy=statistics.mean(
                statistics.mean(b for _, _, b in pairs) for pairs in complete
            ),
            transitions_question_seed_pairs=dict(transitions),
            excluded_exposed_questions=len(item_ids & excluded_item_ids),
            excluded_incomplete_questions=len(item_ids - excluded_item_ids) - len(complete),
        )
    return stats


def summarize(directory, allow_synthetic=False):
    directory = Path(directory)
    manifest = read_json(directory / "manifest.json")
    if manifest["synthetic"] and not allow_synthetic:
        raise ValueError(
            "모의 결과는 연구 성능이 아닙니다. 배관 검사용 요약에만 --allow-synthetic을 사용하세요"
        )
    record_audit = "unverified_legacy_run_use_audit_with_original_data"
    if manifest.get("record_schema_version", 1) >= 2:
        audit = audit_run(directory, require_complete=False)
        if not audit["integrity_ok"]:
            raise ValueError("생성 원문/전달 기록 검수 실패. audit.json을 확인하세요. 요약을 생성하지 않습니다")
        record_audit = "passed"
    rows = [read_json(p) for p in sorted((directory / "records").glob("*.json"))]
    rows_by_key = {tuple(row["key"]): row for row in rows}
    snapshot = directory / "data_snapshot.json"
    item_groups = {i["id"]: i["puzzle_group_id"] for i in read_json(snapshot)["items"]
                   if i.get("puzzle_group_id")} if snapshot.exists() else {}
    if not rows:
        raise ValueError("기록이 없습니다")
    if any(r["fingerprint"] != manifest["fingerprint"] for r in rows):
        raise ValueError("다른 실행의 기록이 섞였습니다")
    if len({digest(r["key"]) for r in rows}) != len(rows):
        raise ValueError("중복 문항 기록이 있습니다")
    plan_path = directory / "plan.json"
    if plan_path.exists():
        plan = read_json(plan_path)
        if plan["fingerprint"] != manifest["fingerprint"]:
            raise ValueError("실행 계획의 해시가 일치하지 않습니다")
        cases = plan["cases"]
    else:
        # 이전 버전 기록도 전체 조건 누락을 숨기지 않는다.
        items = {r["item_id"]: {"id": r["item_id"], "dataset": r["dataset"]} for r in rows}
        if set(items) != set(manifest["item_ids"]):
            raise ValueError(
                "구버전 기록에서 문항 전체가 누락됐습니다. 원본 자료로 계획을 복원하세요"
            )
        cases = {}
        if any(not r["condition"].startswith("online_") for r in rows):
            cases.update(planned_cases(manifest["config"], items.values()))
        for provider, receiver in {
            (r["provider"], r["receiver"]) for r in rows if r["condition"].startswith("online_")
        }:
            cases.update(planned_cases(manifest["config"], items.values(), provider, receiver))
    expected_groups = defaultdict(set)
    for case_id, case in cases.items():
        expected_groups[group_key(case)].add(case_id)
    groups = defaultdict(list)
    for row in rows:
        case_id = digest(row["key"])
        if case_id not in cases or any(
            row.get(k) != cases[case_id].get(k)
            for k in (
                "item_id",
                "seed",
                "dataset",
                "condition",
                "provider",
                "receiver",
                "ratio",
                "budget",
            )
        ):
            raise ValueError("실행 계획과 문항 기록이 일치하지 않습니다")
        groups[group_key(row)].append(row)
    output = []
    seeds = set(manifest["config"]["seeds"])
    for key, expected_ids in expected_groups.items():
        records = groups[key]
        dataset, condition, provider, receiver, ratio, budget = key
        # 미채점 자료는 오답/정답으로 임의 변환하지 않는다.
        ungraded = sum(r["evaluation"]["correct"] is None for r in records)
        expected = len(expected_ids)
        complete_group = {digest(r["key"]) for r in records} == expected_ids
        online = condition.startswith("online_")
        times = [
            r.get("online_end_to_end_seconds")
            if online
            else r.get("generation", {}).get("generation_seconds")
            for r in records
        ]
        times = [t for t in times if t is not None]
        # Surface matches are diagnostic signals, not confirmed answer exposure.
        # Keep every planned item in the primary analysis. Any filtered analysis
        # is separately named and uses the same subset on both sides of a pair.
        exposed_item_ids = {r["item_id"] for r in records if r.get("gold_surface_match")}
        n_exposed = len(exposed_item_ids)
        filtered_records = [r for r in records if r["item_id"] not in exposed_item_ids]
        ungraded_filtered = sum(r["evaluation"]["correct"] is None for r in filtered_records)
        # Online solo ON saves its raw generation but not an offline `trace`
        # object. Parse both ON regimes so missing metadata cannot masquerade as
        # unfinished thinking. Donor budget-limited prefixes are a separate scope.
        thinking_records = [
            r for r in records
            if r["condition"] in ("solo_on", "online_solo_on")
            and r["status"] == "completed" and r.get("generation")
        ]
        trace_states = [
            trace_from_raw(
                r["generation"]["raw_text"], r["prompt"],
                ModelSpec(**manifest["models"][r["receiver"]]),
                allow_empty=True,
            )
            for r in thinking_records
        ]
        complete_traces = sum(bool(trace and trace.strip()) and suffix is not None
                              for trace, suffix in trace_states)
        # Primary accuracy retains invalid_source failures and all selected items.
        accuracy_unfiltered = (
            None
            if ungraded or not complete_group
            else statistics.mean(bool(r["evaluation"]["correct"]) for r in records)
        )
        accuracy_filtered = (
            None
            if ungraded_filtered or not complete_group or not filtered_records
            else statistics.mean(bool(r["evaluation"]["correct"]) for r in filtered_records)
        )
        n_questions = len({r["item_id"] for r in records})
        row = {
            "dataset": dataset,
            "condition": condition,
            "provider": provider,
            "receiver": receiver,
            "ratio": ratio,
            "budget": budget,
            "n_records": len(records),
            "reused_generation_records": sum(bool(r.get("generation_origin")) for r in records),
            "expected_records": expected,
            "complete_group": complete_group,
            "n_questions": n_questions,
            "gold_surface_match_count": n_exposed,
            "n_questions_evaluated": n_questions,
            "n_questions_excluding_gold_surface_match": n_questions - n_exposed,
            "n_records_excluding_gold_surface_match": len(filtered_records),
            "ungraded": ungraded,
            "invalid_source": sum(r["status"] != "completed" for r in records),
            "accuracy": accuracy_unfiltered,
            "accuracy_unfiltered": accuracy_unfiltered,
            "accuracy_excluding_gold_surface_match": (accuracy_filtered if condition in (
                *OFFLINE_TRANSFER, "online_handoff", "online_handoff_fg") else None),
            # 완료 기록만 집계. invalid_source 기록은 생성이 없으므로 율 계산에서 제외한다.
            "strict_answer_only_rate": statistics.mean(
                r["evaluation"].get("strict_answer_only", False)
                for r in records
                if r["status"] == "completed"
            )
            if any(r["status"] == "completed" for r in records)
            else None,
            "strict_answer_only_n": sum(r["status"] == "completed" for r in records),
            "reasoning_marker_generated_count": sum(
                r["evaluation"].get("reasoning_marker_generated", False) for r in records
            ),
            "mean_seconds": statistics.mean(times) if times else None,
            "time_mean_n": len(times),
            "time_scope": "end_to_end_two_models_resident"
            if online
            else "this_generation_only_not_online_latency",
            "paired_vs_solo_off": None,
            "paired_vs_solo_on": None,
            "paired_excluding_gold_surface_match_vs_solo_off": None,
            "paired_excluding_gold_surface_match_vs_solo_on": None,
            "synthetic": manifest["synthetic"],
            "missing_records": expected - len(records),
            "answer_format_failures": sum(
                not r["evaluation"].get("answer_format_valid", False)
                for r in records
                if r["status"] == "completed"
            ),
            "answer_value_failures": sum(
                r["evaluation"].get("answer") is not None
                and not r["evaluation"].get("answer_value_valid", False)
                for r in records if r["status"] == "completed"
            ) if manifest.get("record_schema_version", 1) >= 3 else None,
            "output_contract_failures": sum(
                not r["evaluation"].get("output_contract_valid", False)
                for r in records if r["status"] == "completed"
            ) if manifest.get("record_schema_version", 1) >= 3 else None,
            "gold_selection_candidate_count": sum(
                r.get("exposure", {}).get("gold_selection_candidate", False) for r in records
            ) if manifest.get("record_schema_version", 1) >= 3 else None,
            "exposure_unresolved_count": sum(
                r.get("exposure", {}).get("status") == "unresolved" for r in records
            ) if manifest.get("record_schema_version", 1) >= 3 else None,
            "generation_length_limit_count": sum(
                r.get("generation", {}).get("finish_reason") == "length" for r in records
            ),
            "trace_complete_count": complete_traces,
            "trace_completion_n": len(thinking_records),
            "empty_trace_count": sum(trace is not None and not trace.strip()
                                     and suffix is not None for trace, suffix in trace_states),
            "unfinished_trace_count": sum(trace is not None and suffix is None
                                          for trace, suffix in trace_states),
            "invalid_trace_count": sum(trace is None for trace, _ in trace_states),
            # 1,000 토큰 초과 (완료 기록만 집계)
            "over_1000_tokens_count": sum(
                r["evaluation"].get("over_1000_tokens", False)
                for r in records
                if r["status"] == "completed"
            ),
            # 반복 탐지 (완료 기록만 집계)
            "repetition_detected_count": sum(
                r["evaluation"].get("repetition_detected", False)
                for r in records
                if r["status"] == "completed"
            ),
            # 반복 탐지 AND 길이 상한 도달 동시 발생
            "repetition_and_length_limit_count": sum(
                bool(r["evaluation"].get("repetition_detected", False))
                and r.get("generation", {}).get("finish_reason") == "length"
                for r in records
                if r["status"] == "completed"
            ),
            # 길이 상한 미도달 AND 답 형식 완성
            "answer_completed_count": sum(
                r["evaluation"].get("answer_completed", False)
                for r in records
                if r["status"] == "completed"
            ),
        }
        cached = {}
        for field in ("input_tokens", "output_tokens", "first_forward_seconds"):
            values = [
                r["generation"][field]
                for r in records
                if r.get("generation", {}).get(field) is not None
            ]
            cached[field] = values
            row["mean_receiver_" + field] = statistics.mean(values) if values else None
        output_tok_vals = cached["output_tokens"]
        row["median_receiver_output_tokens"] = (
            statistics.median(output_tok_vals) if output_tok_vals else None
        )
        row["max_receiver_output_tokens"] = max(output_tok_vals) if output_tok_vals else None
        memory = [
            r["generation"]["peak_allocated_bytes"]
            for r in records
            if r.get("generation", {}).get("peak_allocated_bytes") is not None
        ]
        row["max_receiver_device_peak_allocated_bytes"] = max(memory) if memory else None
        if condition in OFFLINE_TRANSFER:
            sources = [
                rows_by_key.get(("solo_on", record["item_id"], provider, record["seed"]), {})
                .get("generation", {})
                for record in records
            ]
            for field in ("input_tokens", "output_tokens"):
                values = [source[field] for source in sources if source.get(field) is not None]
                row["mean_offline_provider_" + field] = statistics.mean(values) if values else None
            costs = []
            for record, source in zip(records, sources):
                receiver_time = (record["generation"].get("generation_seconds")
                                 if record.get("generation") else 0)
                if source.get("generation_seconds") is not None and receiver_time is not None:
                    costs.append(source["generation_seconds"] + receiver_time)
            row["mean_offline_uncached_generation_seconds"] = (
                statistics.mean(costs) if costs else None
            )
            row["offline_uncached_time_n"] = len(costs)
            row["offline_uncached_time_scope"] = (
                "full_provider_and_receiver_generation_excludes_loading_and_transfer"
            )
            for field in ("input_tokens", "output_tokens"):
                totals = [source.get(field, 0) + record.get("generation", {}).get(field, 0)
                          for record, source in zip(records, sources)]
                row["mean_offline_total_" + field] = statistics.mean(totals) if totals else None
            requests = []
            for record in records:
                source_record = rows_by_key.get(
                    ("solo_on", record["item_id"], provider, record["seed"]), {})
                duration = source_record.get("solo_request_seconds")
                processing = record.get("handoff_processing_seconds")
                receiver_duration = record.get("receiver_request_seconds")
                if record["status"] != "completed":
                    receiver_duration = (record.get("failed_receiver_request_seconds")
                                         if record.get("reason") == "receiver_context_limit" else 0)
                # Rebuilt cuts retain the original run's timing, for a different cut.
                cut_times = {} if source_record.get("generation_origin") else source_record.get("cut_processing_seconds")
                parts = (duration, source_record.get("trace_parse_seconds"),
                         (cut_times or {}).get(str(record["ratio"])), processing, receiver_duration)
                if all(part is not None for part in parts):
                    requests.append(sum(parts))
            row["mean_offline_uncached_request_seconds"] = statistics.mean(requests) if requests else None
            row["offline_uncached_request_n"] = len(requests)
            row["offline_request_time_scope"] = (
                "sum_of_separately_measured_provider_request_cut_and_receiver_request_not_online_wall_time"
            )
        if online:
            for field in ("input_tokens", "output_tokens"):
                totals = [(r.get("donor_generation") or {}).get(field, 0)
                          + (r.get("generation") or {}).get(field, 0) for r in records]
                row["mean_online_total_" + field] = statistics.mean(totals) if totals else None
        if condition in ("solo_on", "solo_off", "solo_nothinking"):
            requests = [r["solo_request_seconds"] for r in records
                        if r.get("solo_request_seconds") is not None]
            row["mean_solo_request_seconds"] = statistics.mean(requests) if requests else None
            row["solo_request_time_n"] = len(requests)
        donor_tokens = [
            r["donor_generation"]["output_tokens"] for r in records if r.get("donor_generation")
        ]
        row["mean_online_provider_output_tokens"] = (
            statistics.mean(donor_tokens) if donor_tokens else None
        )
        actual_ratios = [
            r["prefix"]["actual_ratio"] for r in records if r.get("prefix") and not online
        ]
        row["actual_ratio_min"] = min(actual_ratios) if actual_ratios else None
        row["actual_ratio_max"] = max(actual_ratios) if actual_ratios else None
        row["actual_ratio_mean"] = statistics.mean(actual_ratios) if actual_ratios else None
        prefixes = [r for r in records if r.get("prefix") and not online]
        row["prefix_boundary"] = manifest["config"]["boundary"] if prefixes else None
        row["prefix_budget_checked"] = len(prefixes)
        row["prefix_budget_exceeded"] = sum(
            len(r["prefix"]["token_ids"]) > math.floor(r["prefix"]["full_tokens"] * r["ratio"])
            for r in prefixes
        )
        row["prefix_budget_ok"] = row["prefix_budget_exceeded"] == 0 if prefixes else None
        if condition in (*OFFLINE_TRANSFER, "online_handoff", "online_handoff_fg") and not ungraded and complete_group:
            for solo in solo_conditions(manifest["config"]):
                baseline_key = (
                    dataset,
                    "online_" + solo if online else solo,
                    provider if online else None,
                    receiver,
                    None,
                    None,
                )
                baselines = {(r["item_id"], r["seed"]): r for r in groups.get(baseline_key, [])}
                if {digest(r["key"]) for r in baselines.values()} != expected_groups.get(
                    baseline_key, set()
                ):
                    continue
                row["paired_vs_" + solo] = paired_comparison(
                    records, baselines, seeds, item_groups=item_groups or None)
                row["paired_excluding_gold_surface_match_vs_" + solo] = paired_comparison(
                    records, baselines, seeds, exposed_item_ids, item_groups=item_groups or None
                )
        if condition in FG_PAIR_CONDITIONS:
            row.update(free_generation_summary(records))
            pair_key = (dataset, FG_PAIR_CONDITIONS[condition], provider, receiver, ratio, budget)
            pairs = {(r["item_id"], r["seed"]): r for r in groups.get(pair_key, [])}
            if (not ungraded and complete_group
                    and {digest(r["key"]) for r in pairs.values()} == expected_groups.get(pair_key, set())):
                # Same item, seed, receiver and donor cut; only the receiver policy differs.
                pair_records, pair_baselines = records, pairs
                if condition == "online_handoff_fg":
                    # Online FG regenerates its donor live, so a pair counts
                    # only when both receivers were handed the identical
                    # prefix token sequence; mismatches are reported, not
                    # silently paired.
                    pair_records, pair_baselines = [], {}
                    matched = mismatched = 0
                    for r in records:
                        counterpart = pairs.get((r["item_id"], r["seed"]))
                        if counterpart is None:
                            continue
                        own = _prefix_ids_digest(r)
                        if own is not None and own == _prefix_ids_digest(counterpart):
                            pair_records.append(r)
                            pair_baselines[(r["item_id"], r["seed"])] = counterpart
                            matched += 1
                        else:
                            mismatched += 1
                    row["paired_prefix_matched"] = matched
                    row["paired_prefix_mismatched"] = mismatched
                row["paired_vs_force_answer"] = paired_comparison(
                    pair_records, pair_baselines, seeds, item_groups=item_groups or None)
                delivered = {k for k, r in pair_baselines.items() if r["status"] == "completed"}
                row["paired_vs_force_answer_delivered"] = paired_comparison(
                    [r for r in pair_records if r["status"] == "completed"
                     and (r["item_id"], r["seed"]) in delivered],
                    {k: pair_baselines[k] for k in delivered}, seeds, item_groups=item_groups or None)
        output.append(row)
    result = {
        "summary_schema_version": 3 if manifest.get("record_schema_version", 1) >= 3 else 2,
        "prompt_version": manifest["config"].get("prompt_version", 1),
        "answer_policy": manifest["config"].get("answer_policy", "prompt"),
        "accuracy_policy": "all_planned_items_surface_match_filter_is_diagnostic_only",
        "record_audit": record_audit,
        "fingerprint": manifest["fingerprint"],
        "synthetic": manifest["synthetic"],
        "note": "합성 배관 검사 결과. 연구 성능으로 인용 불가."
        if manifest["synthetic"]
        else "실행된 기록만 집계. 미실행 조건과 문항 수를 함께 확인할 것.",
        "groups": output,
        "all_planned_records_present": all(r["complete_group"] for r in output),
        "expected_records": len(cases),
        "actual_records": len(rows),
    }
    atomic_json(directory / "summary.json", result)
    with (directory / "summary.csv").open("w", encoding="utf-8", newline="") as handle:
        fields = list(dict.fromkeys(
            key for row in output for key in row if not key.startswith("paired_")
        ))
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(output)
    return {
        "summary": str(directory / "summary.json"),
        "groups": len(output),
        "synthetic": manifest["synthetic"],
        "all_planned_records_present": result["all_planned_records_present"],
        "expected_records": len(cases),
        "actual_records": len(rows),
    }


def export_review(directory):
    """Export every generation and donor cut; human judgments stay blank."""
    from .exposure import exposure_audit

    directory = Path(directory)
    manifest = read_json(directory / "manifest.json")
    snapshot = directory / "data_snapshot.json"
    items = {i["id"]: i for i in read_json(snapshot)["items"]} if snapshot.exists() else {}
    path = directory / "trace_review.csv"
    if path.exists():
        raise FileExistsError("기존 수동 검토표를 덮어쓰지 않습니다")
    fields = [
        "record_file", "review_scope", "condition", "question_prompt", "item_id",
        "provider", "receiver", "seed", "ratio", "budget", "prefix", "response",
        "trace_status", "finish_reason", "selected_answer", "correct",
        "answer_value_valid", "strict_answer_only", "output_contract_valid",
        "gold_surface_match", "exposure_status", "exposure_evidence",
        "human_answer_exposure", "human_trace_error", "human_error_repeated",
        "reviewer", "notes",
    ]
    with path.open("x", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for record_path in sorted((directory / "records").glob("*.json")):
            row = read_json(record_path)
            ev, gen = row.get("evaluation", {}), row.get("generation", {})
            base = {
                **{k: row.get(k) for k in fields if k in row},
                "record_file": "records/" + record_path.name,
                "review_scope": "handoff" if row.get("prefix") else "generation",
                "question_prompt": row.get("prompt", ""),
                "prefix": row.get("prefix", {}).get("text", "") if row.get("prefix") else "",
                "response": gen.get("raw_text", ""),
                "trace_status": (row.get("trace") or {}).get("status", ""),
                "finish_reason": gen.get("finish_reason", ""),
                "selected_answer": ev.get("answer"),
                "correct": ev.get("correct"),
                **{k: ev.get(k) for k in (
                    "answer_value_valid", "strict_answer_only", "output_contract_valid"
                )},
                "human_answer_exposure": "", "human_trace_error": "",
                "human_error_repeated": "",
            }

            def write_review(entry):
                item = items.get(row["item_id"])
                exposure = exposure_audit(entry["prefix"], item["answer"], item["kind"]) if (
                    entry["prefix"] and item
                ) else None
                entry.update({
                    "gold_surface_match": exposure["gold_surface_match"] if exposure else None,
                    "exposure_status": exposure["status"] if exposure else "not_applicable",
                    "exposure_evidence": json.dumps(exposure["evidence"], ensure_ascii=False)
                    if exposure else "",
                })
                writer.writerow(entry)

            write_review(base)
            for ratio, cut in row.get("cuts", {}).items():
                write_review({
                    **base, "review_scope": "source_cut_error" if "error" in cut else "source_cut",
                    "provider": row["receiver"], "ratio": ratio,
                    "prefix": cut.get("text", ""), "response": "",
                    "notes": cut.get("error", ""),
                })
    return {"path": str(path), "prompt_version": manifest["config"].get("prompt_version", 1)}
