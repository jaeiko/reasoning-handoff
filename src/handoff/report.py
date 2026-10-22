from __future__ import annotations

import csv
import random
import statistics
from collections import defaultdict
from pathlib import Path

from .core import atomic_json, read_json


def paired_bootstrap(differences, repetitions=5000, seed=1729):
    """이미 문제별로 seed 평균을 낸 차이를 재표집한다."""
    if not differences:
        return None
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


def summarize(directory, allow_synthetic=False):
    directory = Path(directory)
    manifest = read_json(directory / "manifest.json")
    if manifest["synthetic"] and not allow_synthetic:
        raise ValueError(
            "모의 결과는 연구 성능이 아닙니다. 배관 검사용 요약에만 --allow-synthetic을 사용하세요"
        )
    rows = [read_json(p) for p in sorted((directory / "records").glob("*.json"))]
    if not rows:
        raise ValueError("기록이 없습니다")
    if any(r["fingerprint"] != manifest["fingerprint"] for r in rows):
        raise ValueError("다른 실행의 기록이 섞였습니다")
    groups = defaultdict(list)
    for row in rows:
        groups[group_key(row)].append(row)
    output = []
    seeds = set(manifest["config"]["seeds"])
    for key, records in groups.items():
        dataset, condition, provider, receiver, ratio, budget = key
        # 미채점 자료는 오답/정답으로 임의 변환하지 않는다.
        ungraded = sum(r["evaluation"]["correct"] is None for r in records)
        expected = manifest["dataset_counts"][dataset] * len(seeds)
        complete_group = len(records) == expected
        online = condition.startswith("online_")
        times = [
            r.get("online_end_to_end_seconds")
            if online
            else r.get("generation", {}).get("generation_seconds")
            for r in records
        ]
        times = [t for t in times if t is not None]
        row = {
            "dataset": dataset,
            "condition": condition,
            "provider": provider,
            "receiver": receiver,
            "ratio": ratio,
            "budget": budget,
            "n_records": len(records),
            "expected_records": expected,
            "complete_group": complete_group,
            "n_questions": len({r["item_id"] for r in records}),
            "ungraded": ungraded,
            "invalid_source": sum(r["status"] != "completed" for r in records),
            "accuracy": None
            if ungraded or not complete_group
            else statistics.mean(bool(r["evaluation"]["correct"]) for r in records),
            "strict_answer_only_rate": statistics.mean(
                r["evaluation"].get("strict_answer_only", False) for r in records
            ),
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
            "synthetic": manifest["synthetic"],
        }
        if condition in ("handoff", "self", "online_handoff") and not ungraded and complete_group:
            for mode in ("off", "on"):
                baseline_key = (
                    dataset,
                    "online_solo_" + mode if online else "solo_" + mode,
                    provider if online else None,
                    receiver,
                    None,
                    None,
                )
                baselines = {(r["item_id"], r["seed"]): r for r in groups.get(baseline_key, [])}
                paired = defaultdict(list)
                paired_seeds = defaultdict(set)
                transitions = defaultdict(int)
                for current in records:
                    before = baselines.get((current["item_id"], current["seed"]))
                    if before is None or before["evaluation"]["correct"] is None:
                        continue
                    a, b = (
                        bool(before["evaluation"]["correct"]),
                        bool(current["evaluation"]["correct"]),
                    )
                    paired[current["item_id"]].append(int(b) - int(a))
                    paired_seeds[current["item_id"]].add(current["seed"])
                    transitions[f"{int(a)}_to_{int(b)}"] += 1
                complete = [
                    statistics.mean(v) for k, v in paired.items() if paired_seeds[k] == seeds
                ]
                stats = paired_bootstrap(complete)
                if stats:
                    stats["transitions_question_seed_pairs"] = dict(transitions)
                    stats["excluded_incomplete_questions"] = len(paired) - len(complete)
                row["paired_vs_solo_" + mode] = stats
        output.append(row)
    result = {
        "fingerprint": manifest["fingerprint"],
        "synthetic": manifest["synthetic"],
        "note": "합성 배관 검사 결과. 연구 성능으로 인용 불가."
        if manifest["synthetic"]
        else "실행된 기록만 집계. 미실행 조건과 문항 수를 함께 확인할 것.",
        "groups": output,
    }
    atomic_json(directory / "summary.json", result)
    with (directory / "summary.csv").open("w", encoding="utf-8", newline="") as handle:
        fields = [k for k in output[0] if not k.startswith("paired_")]
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(output)
    return {
        "summary": str(directory / "summary.json"),
        "groups": len(output),
        "synthetic": manifest["synthetic"],
    }


def export_review(directory):
    """팀원들이 prefix 오류·정답 노출을 원문과 대조할 수 있는 표."""
    directory = Path(directory)
    rows = [read_json(p) for p in sorted((directory / "records").glob("*.json"))]
    path = directory / "trace_review.csv"
    if path.exists():
        raise FileExistsError("기존 수동 검토표를 덮어쓰지 않습니다")
    with path.open("w", encoding="utf-8", newline="") as handle:
        fields = [
            "item_id",
            "provider",
            "receiver",
            "seed",
            "ratio",
            "budget",
            "prefix",
            "response",
            "gold_surface_match",
            "human_answer_exposure",
            "human_trace_error",
            "human_error_repeated",
            "reviewer",
            "notes",
        ]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            if not row.get("prefix"):
                continue
            writer.writerow(
                {
                    **{k: row.get(k) for k in fields if k in row},
                    "prefix": row["prefix"]["text"],
                    "response": row["generation"]["raw_text"],
                }
            )
    return {"path": str(path)}
