import copy
import json
from pathlib import Path

import pytest

from handoff.audit import audit_run
from handoff.core import MODELS, detect_repetition
from handoff.readiness import check_solo
from handoff.report import paired_bootstrap, summarize
from handoff.runner import run, validate_config


ROOT = Path(__file__).parents[1]
CONFIG = ROOT / "configs/pilot_qwen3_4b_8b_v2.json"
DATA = ROOT / "tests/fixtures/synthetic.jsonl"


def test_controlled_pair_changes_only_models_devices_and_family_guard():
    previous = json.loads((ROOT / "configs/pilot_qwen35_v2.json").read_text())
    controlled = json.loads(CONFIG.read_text())
    assert set(controlled["models"]) == {"qwen3_4b", "qwen3_8b"}
    assert {MODELS[key].family for key in controlled["models"]} == {"qwen3"}
    assert controlled["model_pair_policy"] == "same_family"
    assert {k: v for k, v in controlled.items() if k not in (
        "models", "devices", "model_pair_policy"
    )} == {k: v for k, v in previous.items() if k not in ("models", "devices")}
    validate_config(controlled)


def test_family_guard_rejects_mixed_generation_before_creating_a_run(tmp_path, monkeypatch):
    config = json.loads(CONFIG.read_text())
    config["models"] = ["qwen35_4b", "qwen3_8b"]
    config["devices"] = {key: "cuda:0" for key in config["models"]}
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config))
    monkeypatch.setattr("handoff.runner.initialize_model", lambda *a, **k: pytest.fail("loaded"))
    with pytest.raises(ValueError, match="같은 계열"):
        run(path, DATA, tmp_path / "not-created", "transformers", "solo")
    assert not (tmp_path / "not-created").exists()


def test_unknown_pair_policy_is_rejected():
    config = json.loads(CONFIG.read_text())
    config["model_pair_policy"] = True
    with pytest.raises(ValueError, match="model_pair_policy"):
        validate_config(config)


def test_new_pair_runs_all_28_conditions_and_preserves_both_transfer_directions(tmp_path):
    run(CONFIG, DATA, tmp_path, "mock", "all")
    rows = [json.loads(p.read_text()) for p in (tmp_path / "records").glob("*.json")]
    assert len(rows) == 28
    assert {r["receiver"] for r in rows} == {"qwen3_4b", "qwen3_8b"}
    assert {(r["provider"], r["receiver"]) for r in rows if r["condition"] == "handoff"} == {
        ("qwen3_4b", "qwen3_8b"), ("qwen3_8b", "qwen3_4b"),
    }
    assert all(r["evaluation"]["output_contract_valid"] for r in rows)
    assert check_solo(tmp_path)["ready_for_handoff"] and audit_run(tmp_path)["ok"]
    summarize(tmp_path, True)
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert all(g["strict_answer_only_n"] == g["n_records"] for g in summary["groups"])
    before = {p: p.read_bytes() for p in (tmp_path / "records").glob("*.json")}
    run(CONFIG, DATA, tmp_path, "mock", "all")
    assert before == {p: p.read_bytes() for p in before}


@pytest.mark.parametrize("location", ["record", "manifest"])
def test_reviewed_synthetic_comparison_rejects_equal_integer_booleans(tmp_path, location):
    run(CONFIG, DATA, tmp_path, "mock", "solo")
    path = next((tmp_path / "records").glob("*.json")) if location == "record" else (
        tmp_path / "manifest.json"
    )
    data = json.loads(path.read_text())
    assert data["synthetic"] is True
    data["synthetic"] = 1
    path.write_text(json.dumps(data))
    result = audit_run(tmp_path, require_complete=False)
    assert not result["integrity_ok"]
    assert "synthetic_mismatch" in {e["code"] for e in result["errors"]}


def test_reviewed_single_question_ci_is_not_reported_as_a_confidence_interval():
    result = paired_bootstrap([0.5])
    assert result["mean"] == 0.5 and result["n_questions"] == 1 and result["ci95"] is None


def test_reviewed_repetition_last_legal_candidate_is_included():
    span = "ABCDEFGHIJKLMNOPQRST"
    text = "x" + span + "y" + span + "z" * 8 + span
    result = detect_repetition(text)
    assert result["detected"] and result["count"] == 3 and result["span"] == span


def test_completed_only_output_rate_reports_its_denominator(tmp_path):
    config = copy.deepcopy(json.loads((ROOT / "configs/pilot_qwen35.json").read_text()))
    config["provider_max_new_tokens"] = 2
    path = tmp_path / "legacy.json"
    path.write_text(json.dumps(config))
    directory = tmp_path / "run"
    run(path, DATA, directory, "mock", "all")
    summarize(directory, True)
    groups = json.loads((directory / "summary.json").read_text())["groups"]
    for group in groups:
        if group["condition"] in ("handoff", "self"):
            assert group["strict_answer_only_rate"] is None
            assert group["strict_answer_only_n"] == 0
            assert group["accuracy"] == 0 and group["invalid_source"] == 2
