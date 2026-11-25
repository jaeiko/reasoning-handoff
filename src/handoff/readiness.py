"""Mechanical solo readiness; incorrect answers remain part of the experiment."""

from pathlib import Path

from .audit import audit_run, trace_from_raw
from .core import ModelSpec, atomic_json, evaluate_output, read_json
from .plan import planned_cases, solo_conditions
from .prefix_budget import prefix_budget_policy


def check_solo(directory, output=None, *, allow_legacy_boundary=False):
    directory = Path(directory)
    output = Path(output) if output else directory / "solo_readiness.json"
    # Apply the same evidence protection as audit_run before writing the report.
    audit = audit_run(directory, output=output, require_complete=False)
    blockers = []
    if not audit["integrity_ok"]:
        blockers.append({"code": "record_integrity", "errors": audit["errors"]})
        report = {
            "readiness_schema_version": 1, "fingerprint": audit.get("fingerprint"),
            "synthetic": audit.get("synthetic"), "ready_for_handoff": False,
            "expected_solo_records": None, "present_solo_records": None,
            "blockers": blockers,
            "prefix_budget_ok": audit.get("prefix_budget_ok"),
            "prefix_budget": audit.get("prefix_budget"),
        }
        atomic_json(output, report)
        return report
    manifest = read_json(directory / "manifest.json")
    policy = prefix_budget_policy(
        manifest["config"], allow_legacy_boundary=allow_legacy_boundary,
    )
    if not policy["ready"] or (
        audit["prefix_budget_ok"] is False and not policy["legacy_opt_in"]
    ):
        blockers.append({"code": "prefix_budget", "detail": audit["prefix_budget"]})
    plan = read_json(directory / "plan.json")["cases"]
    record_failures = manifest["config"].get("source_failure_policy") == "record"
    sample_failures = []
    items = {x["id"]: x for x in read_json(directory / "data_snapshot.json")["items"]}
    cases = {key: c for key, c in planned_cases(manifest["config"], items.values()).items()
             if c["condition"] in solo_conditions(manifest["config"])}
    if set(cases) - set(plan):
        blockers.append({"code": "incomplete_solo_plan"})
    present = 0
    for key, case in cases.items():
        path = directory / "records" / (key + ".json")
        if not path.exists():
            blockers.append({"code": "missing_solo", "key": case["key"]})
            continue
        present += 1
        row = read_json(path)
        if row["status"] != "completed":
            blockers.append({"code": "incomplete_solo", "key": case["key"]})
            continue
        on = case["condition"] == "solo_on"
        spec = ModelSpec(**manifest["models"][row["receiver"]])
        gen = row["generation"]
        suffix = trace_from_raw(
            gen["raw_text"], row["prompt"], spec, allow_empty=record_failures,
        )[1] if on else gen["raw_text"]
        result = evaluate_output(
            {**gen, "text": suffix or "", "answer_raw_text": suffix or ""},
            items[row["item_id"]], not on, strict=True,
        )
        issues = sample_failures if record_failures else blockers
        if on and (suffix is None or row.get("trace", {}).get("status") != "complete"):
            issues.append({
                "code": "empty_source" if row.get("trace", {}).get("status") == "empty"
                else "unclosed_source", "key": case["key"],
            })
        if gen["finish_reason"] == "length":
            issues.append({"code": "token_limit", "key": case["key"]})
        if not result["output_contract_valid"]:
            issues.append({"code": "answer_contract", "key": case["key"]})
        if on:
            for ratio in set(manifest["config"]["ratios"] + manifest["config"]["self_ratios"]):
                cut = row.get("cuts", {}).get(str(ratio))
                if not cut or "error" in cut:
                    issues.append({"code": "missing_cut", "key": case["key"], "ratio": ratio})
    if not cases:
        blockers.append({"code": "no_solo_plan"})
    report = {
        "readiness_schema_version": 1,
        "fingerprint": manifest["fingerprint"],
        "synthetic": manifest["synthetic"],
        "ready_for_handoff": not blockers,
        "expected_solo_records": len(cases),
        "present_solo_records": present,
        "blockers": blockers,
        "sample_failures": sample_failures,
        "source_failure_policy": manifest["config"].get("source_failure_policy", "abort"),
        "prefix_budget_policy": policy,
        "prefix_budget_ok": audit["prefix_budget_ok"],
        "prefix_budget": audit["prefix_budget"],
        "warnings": audit["warnings"],
        "scope": "record_integrity_source_completion_and_final_answer_contract",
        "note": "정답률·추론의 타당성·의미상 정답 노출은 준비 통과 조건이 아닙니다. 실패 사례는 삭제하지 않습니다.",
    }
    atomic_json(output, report)
    return report
