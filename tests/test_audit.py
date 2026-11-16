import json
import shutil
from pathlib import Path

import pytest

from handoff.audit import audit_run
from handoff.cli import main
from handoff.core import digest
from handoff.report import summarize
from handoff.runner import run

ROOT = Path(__file__).parents[1]
CONFIG = ROOT / "configs/pilot_qwen35.json"
DATA = ROOT / "tests/fixtures/synthetic.jsonl"


@pytest.fixture
def saved_run(tmp_path):
    run(CONFIG, DATA, tmp_path, "mock", "all")
    return tmp_path


def test_audit_and_durable_events_cover_offline_online_and_resume(saved_run):
    for provider, receiver in [("qwen35_4b", "qwen3_8b"), ("qwen3_8b", "qwen35_4b")]:
        run(CONFIG, DATA, saved_run, "mock", "online", provider=provider, receiver=receiver)
    before = {p: p.read_bytes() for p in (saved_run / "records").glob("*.json")}
    result = audit_run(saved_run)
    assert result["ok"] and result["complete"] and result["integrity_ok"]
    assert result["actual_records"] == result["expected_records"] == 48
    assert result["counts"]["correct_from_raw"] == 24
    assert result["counts"]["records_with_answer"] == 48
    assert before == {p: p.read_bytes() for p in before}
    run(CONFIG, DATA, saved_run, "mock", "all")
    events = [
        json.loads(line) for line in (saved_run / "logs/events.jsonl").read_text().splitlines()
    ]
    assert sum(e["event"] == "case_saved" for e in events) == 48
    assert events[-1]["event"] == "stage_completed"
    assert all(e["timestamp_utc"] and e["fingerprint"] and e["pid"] for e in events)


def test_bidirectional_online_plans_every_case_before_loading_and_counts_completed_on(
    tmp_path, monkeypatch,
):
    from handoff.backend import create_backend

    loads = []

    def check_plan_at_load(name, spec, device, dtype):
        plan = json.loads((tmp_path / "plan.json").read_text())["cases"]
        assert len(plan) == 20
        loads.append(spec.key)
        return create_backend(name, spec, device, dtype)

    monkeypatch.setattr("handoff.runner.create_backend", check_plan_at_load)
    config = ROOT / "configs/pilot_qwen3_4b_8b_v2.json"
    for _ in range(2):
        main([
            "run", "--config", str(config), "--data", str(DATA), "--output", str(tmp_path),
            "--backend", "mock", "--stage", "online", "--both-directions",
        ])
    assert loads == ["qwen3_4b", "qwen3_8b"]
    audit = audit_run(tmp_path)
    assert audit["ok"] and audit["expected_records"] == audit["actual_records"] == 20
    summarize(tmp_path, allow_synthetic=True)
    groups = json.loads((tmp_path / "summary.json").read_text())["groups"]
    on = [g for g in groups if g["condition"] == "online_solo_on"]
    assert len(on) == 2
    assert all(g["trace_complete_count"] == 2 and g["mean_seconds"] is None for g in on)


@pytest.mark.parametrize(
    "mutation,expected_code",
    [
        ("fabricated_answer", "score_mismatch"),
        ("prefix", "source_cut"),
        ("prompt", "prefix_prompt"),
        ("source_digest", "source_digest"),
        ("fingerprint", "record_fingerprint"),
        ("tokens", "output_tokens"),
        ("invalid_source", "invalid_source_score"),
    ],
)
def test_audit_detects_fabricated_scores_and_broken_handoffs(saved_run, mutation, expected_code):
    path, row = next(
        (p, r)
        for p in (saved_run / "records").glob("*.json")
        if (r := json.loads(p.read_text()))["condition"] == "handoff"
        and r["item_id"] == "synthetic/1"
    )
    if mutation == "fabricated_answer":
        # Remove the actual answer while leaving the stored "correct=True".
        row["generation"]["text"] = row["generation"]["raw_text"] = "No final answer."
        row["generation"]["ids"] = list(b"No final answer.")
        row["generation"]["output_tokens"] = len(row["generation"]["ids"])
    elif mutation == "prefix":
        row["prefix"]["text"] = "A different trace."
    elif mutation == "prompt":
        row["prompt"] = row["prompt"].replace(row["prefix"]["text"], "A different trace.")
    elif mutation == "source_digest":
        row["source_record_digest"] = "changed"
    elif mutation == "fingerprint":
        row["fingerprint"] = "another run"
    elif mutation == "tokens":
        row["generation"]["output_tokens"] += 1
    else:
        row["status"] = "invalid_source"
    path.write_text(json.dumps(row))
    result = audit_run(saved_run)
    assert not result["ok"] and not result["integrity_ok"]
    assert expected_code in {error["code"] for error in result["errors"]}
    assert not json.loads((saved_run / "audit.json").read_text())["ok"]
    with pytest.raises(ValueError, match="검수 실패"):
        summarize(saved_run, True)
    assert not (saved_run / "summary.json").exists()


def test_audit_detects_modified_question_snapshot(saved_run):
    path = saved_run / "data_snapshot.json"
    snapshot = json.loads(path.read_text())
    snapshot["items"][0]["answer"] = "B"
    path.write_text(json.dumps(snapshot))
    result = audit_run(saved_run)
    assert not result["ok"]
    assert "data_digest" in {e["code"] for e in result["errors"]}


def test_audit_handles_missing_duplicate_and_malformed_records(saved_run):
    path = next((saved_run / "records").glob("*.json"))
    shutil.copyfile(path, saved_run / "records/duplicate.json")
    result = audit_run(saved_run)
    assert "duplicate_record" in {e["code"] for e in result["errors"]}
    (saved_run / "records/duplicate.json").unlink()
    path.unlink()
    result = audit_run(saved_run)
    assert not result["complete"] and not result["ok"] and result["missing_case_ids"]
    path.write_text("{")
    result = audit_run(saved_run)
    assert "record_json" in {e["code"] for e in result["errors"]}


def test_audit_cli_distinguishes_missing_cases_and_integrity_errors(tmp_path):
    run(CONFIG, DATA, tmp_path, "mock", "solo")
    assert audit_run(tmp_path, require_complete=False)["ok"]
    with pytest.raises(SystemExit) as exc:
        main(["audit", str(tmp_path)])
    assert exc.value.code == 2
    main(["audit", str(tmp_path), "--allow-incomplete"])
    path = next((tmp_path / "records").glob("*.json"))
    row = json.loads(path.read_text())
    row["evaluation"]["correct"] = not row["evaluation"]["correct"]
    path.write_text(json.dumps(row))
    with pytest.raises(SystemExit) as exc:
        main(["audit", str(tmp_path), "--allow-incomplete"])
    assert exc.value.code == 2


def test_legacy_audit_can_use_original_data_without_rewriting_records(saved_run):
    snapshot = saved_run / "data_snapshot.json"
    snapshot.unlink()
    assert not audit_run(saved_run)["ok"]
    assert audit_run(saved_run, data_path=DATA)["ok"]


@pytest.mark.parametrize(
    "target", ["manifest.json", "plan.json", "data_snapshot.json", "records/report.json"]
)
def test_audit_cannot_overwrite_evidence(saved_run, target):
    with pytest.raises(ValueError, match="덮어쓸"):
        audit_run(saved_run, output=saved_run / target)


def test_failed_stage_leaves_a_durable_event_and_saved_snapshot(tmp_path, monkeypatch):
    def failure(*args, **kwargs):
        raise RuntimeError("simulated model load failure")

    monkeypatch.setattr("handoff.runner.create_backend", failure)
    with pytest.raises(RuntimeError, match="simulated"):
        run(CONFIG, DATA, tmp_path, "mock", "all")
    events = [
        json.loads(line) for line in (tmp_path / "logs/events.jsonl").read_text().splitlines()
    ]
    assert events[-1]["event"] == "stage_failed"
    assert events[-1]["error_type"] == "RuntimeError"
    snapshot = json.loads((tmp_path / "data_snapshot.json").read_text())
    assert digest(snapshot["items"]) == snapshot["data_digest"]


@pytest.mark.parametrize("config_name", ["pilot_gemma4.json", "pilot_qwen3.json"])
def test_audit_accepts_registered_family_prompt_and_trace_formats(tmp_path, config_name):
    run(ROOT / "configs" / config_name, DATA, tmp_path, "mock", "all")
    assert audit_run(tmp_path)["ok"]


def test_audit_detects_an_online_prefix_from_a_different_donor(saved_run):
    run(CONFIG, DATA, saved_run, "mock", "online", provider="qwen35_4b", receiver="qwen3_8b")
    path, row = next(
        (p, r)
        for p in (saved_run / "records").glob("*.json")
        if (r := json.loads(p.read_text()))["condition"] == "online_handoff"
    )
    # Keep the target prompt internally consistent with the changed prefix;
    # it must still be rejected because the actual donor did not produce it.
    old = row["prefix"]["text"]
    row["prefix"]["text"] = "A fabricated donor trace."
    row["prompt"] = row["prompt"].replace(old, row["prefix"]["text"])
    path.write_text(json.dumps(row))
    result = audit_run(saved_run)
    assert not result["ok"]
    assert "online_source" in {e["code"] for e in result["errors"]}
