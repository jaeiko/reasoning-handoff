#!/usr/bin/env python3
"""두 Receiver 예산 조건의 smoke test 결과를 나란히 비교한다.

사용법:
    python scripts/compare_receiver_budget.py runs/qwen35_logiqa_smoke runs/qwen35_r1024_logiqa_smoke
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path


def load_summary(directory: Path):
    return json.loads((directory / "summary.json").read_text(encoding="utf-8"))


def load_records(directory: Path):
    records = []
    for path in sorted((directory / "records").glob("*.json")):
        records.append(json.loads(path.read_text(encoding="utf-8")))
    return records


def group_match_key(group):
    return (
        group["condition"],
        group.get("provider"),
        group["receiver"],
        group.get("ratio"),
    )


def record_match_key(record):
    return (record["item_id"], record["seed"], record.get("condition"), record.get("receiver"))


# ── Provider trace 동일성 검증 ──────────────────────────────────────────


def verify_traces(dir_a: Path, dir_b: Path):
    """두 run의 solo_on 레코드에서 trace text와 cuts를 비교한다."""
    records_a = {
        (r["item_id"], r["seed"], r["receiver"]): r
        for r in load_records(dir_a)
        if r.get("condition") == "solo_on"
    }
    records_b = {
        (r["item_id"], r["seed"], r["receiver"]): r
        for r in load_records(dir_b)
        if r.get("condition") == "solo_on"
    }
    keys = sorted(set(records_a) & set(records_b))
    if not keys:
        return {"status": "no_matching_solo_on", "pairs": 0, "details": []}
    results = []
    all_match = True
    for key in keys:
        a, b = records_a[key], records_b[key]
        trace_a = a.get("trace") or {}
        trace_b = b.get("trace") or {}
        status_match = trace_a.get("status") == trace_b.get("status")
        text_match = trace_a.get("text") == trace_b.get("text")
        cuts_a = a.get("cuts", {})
        cuts_b = b.get("cuts", {})
        cuts_match = True
        cut_details = {}
        for ratio_key in sorted(set(cuts_a) | set(cuts_b)):
            ca = cuts_a.get(ratio_key, {})
            cb = cuts_b.get(ratio_key, {})
            match = ca.get("text") == cb.get("text")
            if not match:
                cuts_match = False
            cut_details[ratio_key] = match
        row_match = status_match and text_match and cuts_match
        if not row_match:
            all_match = False
        results.append({
            "item_id": key[0],
            "seed": key[1],
            "model": key[2],
            "trace_status_a": trace_a.get("status"),
            "trace_status_b": trace_b.get("status"),
            "status_match": status_match,
            "text_match": text_match,
            "trace_tokens_a": len(trace_a.get("ids", [])),
            "trace_tokens_b": len(trace_b.get("ids", [])),
            "cuts_match": cuts_match,
            "cut_details": cut_details,
        })
    return {
        "status": "all_identical" if all_match else "differences_found",
        "pairs": len(keys),
        "all_match": all_match,
        "details": results,
    }


# ── 유효 완료 정확도 계산 ───────────────────────────────────────────────


def completed_accuracy(records):
    """status=completed이면서 answer_format_valid=True인 레코드의 정확도."""
    valid = [
        r for r in records
        if r["status"] == "completed"
        and r.get("evaluation", {}).get("answer_format_valid", False)
    ]
    if not valid:
        return None
    return sum(bool(r["evaluation"]["correct"]) for r in valid) / len(valid)


def completed_count(records):
    """answer_format_valid=True인 레코드 수."""
    return sum(
        1 for r in records
        if r["status"] == "completed"
        and r.get("evaluation", {}).get("answer_format_valid", False)
    )


# ── 그룹 → 레코드 매핑 ─────────────────────────────────────────────────


def records_by_group(records, groups):
    """summary 그룹 키 → 해당 레코드 리스트."""
    index = defaultdict(list)
    for r in records:
        key = (
            r.get("condition"),
            r.get("provider"),
            r.get("receiver"),
            r.get("ratio"),
        )
        index[key].append(r)
    return index


# ── 메인 비교 ───────────────────────────────────────────────────────────


def compare(dir_a: Path, dir_b: Path):
    summary_a = load_summary(dir_a)
    summary_b = load_summary(dir_b)
    records_a = load_records(dir_a)
    records_b = load_records(dir_b)

    config_a = json.loads((dir_a / "manifest.json").read_text(encoding="utf-8"))["config"]
    config_b = json.loads((dir_b / "manifest.json").read_text(encoding="utf-8"))["config"]
    budget_a = config_a["receiver_max_new_tokens"]
    budget_b = config_b["receiver_max_new_tokens"]

    # 설정 차이 확인: receiver_max_new_tokens만 달라야 함
    config_diff = {}
    for key in set(config_a) | set(config_b):
        if config_a.get(key) != config_b.get(key):
            config_diff[key] = {"a": config_a.get(key), "b": config_b.get(key)}

    # 그룹 매칭
    groups_a = {group_match_key(g): g for g in summary_a["groups"]}
    groups_b = {group_match_key(g): g for g in summary_b["groups"]}
    rec_index_a = records_by_group(records_a, groups_a)
    rec_index_b = records_by_group(records_b, groups_b)

    matched_keys = sorted(set(groups_a) & set(groups_b))

    # Provider trace 검증
    trace_verification = verify_traces(dir_a, dir_b)

    rows = []
    for key in matched_keys:
        ga, gb = groups_a[key], groups_b[key]
        recs_a = rec_index_a.get(key, [])
        recs_b = rec_index_b.get(key, [])
        condition, provider, receiver, ratio = key
        comp_acc_a = completed_accuracy(recs_a)
        comp_acc_b = completed_accuracy(recs_b)
        comp_count_a = completed_count(recs_a)
        comp_count_b = completed_count(recs_b)
        rows.append({
            "condition": condition,
            "provider": provider,
            "receiver": receiver,
            "ratio": ratio,
            # 전체 정확도 (invalid_source, length_limit 포함)
            f"accuracy_{budget_a}": ga.get("accuracy"),
            f"accuracy_{budget_b}": gb.get("accuracy"),
            # 유효 완료 정확도
            f"completed_accuracy_{budget_a}": comp_acc_a,
            f"completed_accuracy_{budget_b}": comp_acc_b,
            f"completed_n_{budget_a}": comp_count_a,
            f"completed_n_{budget_b}": comp_count_b,
            # 실패 구분
            f"answer_format_failures_{budget_a}": ga.get("answer_format_failures"),
            f"answer_format_failures_{budget_b}": gb.get("answer_format_failures"),
            f"generation_length_limit_{budget_a}": ga.get("generation_length_limit_count"),
            f"generation_length_limit_{budget_b}": gb.get("generation_length_limit_count"),
            f"invalid_source_{budget_a}": ga.get("invalid_source"),
            f"invalid_source_{budget_b}": gb.get("invalid_source"),
            # 토큰·시간
            f"mean_output_tokens_{budget_a}": ga.get("mean_receiver_output_tokens"),
            f"mean_output_tokens_{budget_b}": gb.get("mean_receiver_output_tokens"),
            f"mean_seconds_{budget_a}": ga.get("mean_seconds"),
            f"mean_seconds_{budget_b}": gb.get("mean_seconds"),
            "n_records": ga.get("n_records"),
        })

    result = {
        "run_a": str(dir_a),
        "run_b": str(dir_b),
        "budget_a": budget_a,
        "budget_b": budget_b,
        "config_differences": config_diff,
        "groups_matched": len(matched_keys),
        "groups_only_a": len(set(groups_a) - set(groups_b)),
        "groups_only_b": len(set(groups_b) - set(groups_a)),
        "trace_verification": trace_verification,
        "comparison": rows,
    }
    return result


# ── 출력 ────────────────────────────────────────────────────────────────


def fmt(v, width=8):
    if v is None:
        return "-".rjust(width)
    if isinstance(v, float):
        return f"{v:.3f}".rjust(width)
    return str(v).rjust(width)


def print_table(result):
    ba, bb = result["budget_a"], result["budget_b"]
    rows = result["comparison"]

    # 헤더
    print(f"\n{'='*120}")
    print(f"  Receiver Budget 비교: {ba} vs {bb}")
    print(f"  Run A: {result['run_a']}")
    print(f"  Run B: {result['run_b']}")
    print(f"{'='*120}")

    # 설정 차이
    diff = result["config_differences"]
    if diff:
        print("\n  설정 차이:")
        for key, vals in diff.items():
            print(f"    {key}: {vals['a']} → {vals['b']}")
    print()

    # Trace 검증
    tv = result["trace_verification"]
    print(f"  Provider trace 동일성: {tv['status']} ({tv['pairs']}쌍 비교)")
    if tv.get("details"):
        for d in tv["details"]:
            mark = "OK" if d["status_match"] and d["text_match"] and d["cuts_match"] else "DIFF"
            print(f"    [{mark}] {d['model']}/{d['item_id']} "
                  f"trace={d['trace_status_a']}/{d['trace_status_b']} "
                  f"tokens={d['trace_tokens_a']}/{d['trace_tokens_b']} "
                  f"text={'=' if d['text_match'] else '!='} "
                  f"cuts={d['cut_details']}")
    print()

    # 정확도 테이블
    header = (
        f"{'condition':>12} {'provider':>10} {'receiver':>10} {'ratio':>6}"
        f" | {'acc_' + str(ba):>8} {'acc_' + str(bb):>8}"
        f" | {'c_acc_' + str(ba):>8} {'c_acc_' + str(bb):>8}"
        f"  {'c_n_' + str(ba):>5} {'c_n_' + str(bb):>5}"
        f" | {'fmt_' + str(ba):>5} {'fmt_' + str(bb):>5}"
        f"  {'len_' + str(ba):>5} {'len_' + str(bb):>5}"
        f"  {'inv_' + str(ba):>5} {'inv_' + str(bb):>5}"
        f" | {'tok_' + str(ba):>8} {'tok_' + str(bb):>8}"
        f"  {'sec_' + str(ba):>7} {'sec_' + str(bb):>7}"
    )
    print(header)
    print("-" * len(header))
    for r in rows:
        print(
            f"{str(r['condition']):>12} "
            f"{str(r['provider'] or '-'):>10} "
            f"{str(r['receiver'] or '-'):>10} "
            f"{fmt(r['ratio'], 6)}"
            f" | {fmt(r.get(f'accuracy_{ba}'))} {fmt(r.get(f'accuracy_{bb}'))}"
            f" | {fmt(r.get(f'completed_accuracy_{ba}'))} {fmt(r.get(f'completed_accuracy_{bb}'))}"
            f"  {fmt(r.get(f'completed_n_{ba}'), 5)} {fmt(r.get(f'completed_n_{bb}'), 5)}"
            f" | {fmt(r.get(f'answer_format_failures_{ba}'), 5)} {fmt(r.get(f'answer_format_failures_{bb}'), 5)}"
            f"  {fmt(r.get(f'generation_length_limit_{ba}'), 5)} {fmt(r.get(f'generation_length_limit_{bb}'), 5)}"
            f"  {fmt(r.get(f'invalid_source_{ba}'), 5)} {fmt(r.get(f'invalid_source_{bb}'), 5)}"
            f" | {fmt(r.get(f'mean_output_tokens_{ba}'))} {fmt(r.get(f'mean_output_tokens_{bb}'))}"
            f"  {fmt(r.get(f'mean_seconds_{ba}'), 7)} {fmt(r.get(f'mean_seconds_{bb}'), 7)}"
        )

    # 요약 통계
    total_a = sum(r.get(f"answer_format_failures_{ba}") or 0 for r in rows)
    total_b = sum(r.get(f"answer_format_failures_{bb}") or 0 for r in rows)
    limit_a = sum(r.get(f"generation_length_limit_{ba}") or 0 for r in rows)
    limit_b = sum(r.get(f"generation_length_limit_{bb}") or 0 for r in rows)
    inv_a = sum(r.get(f"invalid_source_{ba}") or 0 for r in rows)
    inv_b = sum(r.get(f"invalid_source_{bb}") or 0 for r in rows)
    accs_a = [r[f"accuracy_{ba}"] for r in rows if r[f"accuracy_{ba}"] is not None]
    accs_b = [r[f"accuracy_{bb}"] for r in rows if r[f"accuracy_{bb}"] is not None]

    print(f"\n{'─'*60}")
    print(f"  총 answer_format_failures:     {ba}={total_a}  {bb}={total_b}")
    print(f"  총 generation_length_limit:     {ba}={limit_a}  {bb}={limit_b}")
    print(f"  총 invalid_source:              {ba}={inv_a}  {bb}={inv_b}")
    if accs_a and accs_b:
        mean_a = sum(accs_a) / len(accs_a)
        mean_b = sum(accs_b) / len(accs_b)
        print(f"  평균 accuracy (전체 그룹):      {ba}={mean_a:.3f}  {bb}={mean_b:.3f}")
    print()


def main():
    if len(sys.argv) != 3:
        print("사용법: python scripts/compare_receiver_budget.py <run_dir_a> <run_dir_b>")
        sys.exit(2)
    dir_a, dir_b = Path(sys.argv[1]), Path(sys.argv[2])
    for d in (dir_a, dir_b):
        if not (d / "summary.json").exists():
            print(f"오류: {d}/summary.json이 없습니다. 먼저 summarize를 실행하세요.")
            sys.exit(1)
    result = compare(dir_a, dir_b)
    print_table(result)

    # JSON 저장
    output_path = dir_b / "comparison.json"
    output_path.write_text(
        json.dumps(result, ensure_ascii=False, indent=2, default=str) + "\n",
        encoding="utf-8",
    )
    print(f"  비교 결과 저장: {output_path}")


if __name__ == "__main__":
    main()
