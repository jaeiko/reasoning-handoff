"""Exercise the default execution path, not just the opt-in cutter."""

import json
import math
from pathlib import Path

import pytest

from handoff.audit import audit_run
from handoff.backend import MockBackend, MockTokenizer
from handoff.core import cut_trace
from handoff.prefix_budget import NoUsablePrefixError, PrefixIntegrityError
from handoff.preflight import preflight
from handoff.readiness import check_solo
from handoff.report import summarize
from handoff.runner import run


ROOT = Path(__file__).parents[1]
DATA = ROOT / "tests/fixtures/synthetic.jsonl"
CONFIG = ROOT / "configs/pilot_qwen3_4b_8b_v2.json"


def config_file(tmp_path, boundary):
    config = json.loads(CONFIG.read_text())
    config["boundary"] = boundary
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config))
    return path


def test_every_shipped_config_uses_the_bounded_default():
    configs = list((ROOT / "configs").glob("*.json"))
    assert configs
    assert all(json.loads(p.read_text())["boundary"] == "sentence_budget" for p in configs)
    tokenizer = MockTokenizer()
    ids = tokenizer.encode("First compare facts. Then check alternatives. Conclude.")
    for ratio in (0.25, 0.5, 0.75, 1):
        cut = cut_trace(ids, tokenizer, ratio)
        assert cut["boundary"] == "sentence_budget"
        assert 0 < len(cut["token_ids"]) <= math.floor(len(ids) * ratio)


@pytest.mark.parametrize("boundary", ["token", "sentence_budget"])
def test_zero_token_cap_never_sends_a_whole_short_trace(boundary):
    with pytest.raises(NoUsablePrefixError, match="한 토큰보다"):
        cut_trace([65], MockTokenizer(), 0.75, boundary)
    assert cut_trace([65], MockTokenizer(), 1, boundary)["text"] == "A"


@pytest.mark.parametrize("ratio", [True, False, float("nan"), float("inf"), 0, 1.01])
def test_invalid_ratio_cannot_enter_the_default_cutter(ratio):
    with pytest.raises(ValueError):
        cut_trace([65, 66], MockTokenizer(), ratio)


def test_legacy_policy_stops_before_loading_or_creating_run(tmp_path, monkeypatch):
    cfg = config_file(tmp_path, "sentence")
    output = tmp_path / "run"

    def forbidden(*args, **kwargs):
        pytest.fail("unsafe offline policy reached model or dependency work")

    monkeypatch.setattr("handoff.runner.initialize_model", forbidden)
    monkeypatch.setattr("handoff.preflight.dependency_errors", forbidden)
    with pytest.raises(ValueError, match="allow-legacy-boundary"):
        run(cfg, DATA, output, "mock", "all")
    assert not output.exists()
    result = preflight(cfg)
    assert not result["ready"]
    assert result["scope"] == "prefix_budget_policy_before_gpu_or_download"


def test_legacy_reproduction_reports_overruns_and_never_passes_as_bounded(tmp_path):
    cfg = config_file(tmp_path, "sentence")
    output = tmp_path / "run"
    run(cfg, DATA, output, "mock", "all", allow_legacy_boundary=True)
    audit = audit_run(output)
    assert audit["integrity_ok"] and audit["complete"]
    assert not audit["ok"] and audit["prefix_budget_ok"] is False
    assert audit["prefix_budget"]["source_cuts"]["partial_over_budget"] > 0
    assert audit["prefix_budget"]["receiver_prefixes"]["handoff"]["partial_over_budget"] > 0
    assert {"legacy_unbounded_boundary", "prefix_budget_exceeded"} <= {
        warning["code"] for warning in audit["warnings"]
    }
    assert not check_solo(output)["ready_for_handoff"]
    assert check_solo(output, allow_legacy_boundary=True)["ready_for_handoff"]
    summarize(output, allow_synthetic=True)
    groups = json.loads((output / "summary.json").read_text())["groups"]
    partial = [g for g in groups if g["condition"] == "handoff" and g["ratio"] < 1]
    assert any(g["prefix_budget_exceeded"] > 0 and g["prefix_budget_ok"] is False
               for g in partial)
    assert all(g["actual_ratio_min"] <= g["actual_ratio_mean"] <= g["actual_ratio_max"]
               for g in partial)


def test_online_does_not_apply_the_offline_ratio_policy(tmp_path):
    cfg = config_file(tmp_path, "sentence")
    result = run(cfg, DATA, tmp_path / "run", "mock", "online", both_directions=True)
    assert result["prefix_budget_policy"]["applies"] is False
    assert result["prefix_budget_policy"]["cap_guaranteed_by_policy"] is None


@pytest.mark.parametrize("boundary", ["token", "sentence_budget"])
def test_independent_audit_uses_original_ids_not_a_fabricated_length(tmp_path, boundary):
    cfg = config_file(tmp_path, boundary)
    output = tmp_path / "run"
    run(cfg, DATA, output, "mock", "solo")
    path, row = next((p, r) for p in (output / "records").glob("*.json")
                     if (r := json.loads(p.read_text()))["condition"] == "solo_on")
    cut = row["cuts"]["0.25"]
    # Falsify metadata to make its own claimed cap look sufficient.
    cut.update(token_ids=row["trace"]["ids"], text=row["trace"]["text"],
               tokens=1, full_tokens=len(row["trace"]["ids"]) * 4, actual_ratio=0.25)
    path.write_text(json.dumps(row))
    audit = audit_run(output, require_complete=False)
    assert not audit["integrity_ok"] and audit["prefix_budget_ok"] is False
    assert "source_cut_budget" in {e["code"] for e in audit["errors"]}


@pytest.mark.parametrize("mutation", ["over_cap", "text_mismatch"])
def test_receiver_never_generates_from_an_invalid_cached_prefix(tmp_path, monkeypatch, mutation):
    output = tmp_path / "run"
    run(CONFIG, DATA, output, "mock", "solo")
    for path in (output / "records").glob("*.json"):
        row = json.loads(path.read_text())
        if row["condition"] == "solo_on":
            for cut in row["cuts"].values():
                cut["text"] = row["trace"]["text"]
                if mutation == "over_cap":
                    cut.update(token_ids=row["trace"]["ids"],
                               tokens=len(row["trace"]["ids"]), actual_ratio=1)
            path.write_text(json.dumps(row))
    # Bypass readiness to exercise the last check at the actual receiver boundary.
    monkeypatch.setattr("handoff.readiness.check_solo", lambda *a, **k: {"ready_for_handoff": True})
    monkeypatch.setattr("handoff.runner.warm_backend", lambda *a, **k: None)

    def forbidden(*args, **kwargs):
        pytest.fail("invalid cached prefix reached receiver generation")

    monkeypatch.setattr(MockBackend, "generate", forbidden)
    with pytest.raises(ValueError, match="토큰 상한|전달 문자열"):
        run(CONFIG, DATA, output, "mock", "handoff")
    assert all(json.loads(p.read_text())["condition"] in ("solo_on", "solo_off")
               for p in (output / "records").glob("*.json"))


@pytest.mark.parametrize("field,value", [("cuts", None), ("trace", ["bad trace"])])
def test_malformed_source_fields_remain_a_reported_audit_failure(tmp_path, field, value):
    output = tmp_path / "run"
    run(CONFIG, DATA, output, "mock", "solo")
    path, row = next((p, r) for p in (output / "records").glob("*.json")
                     if (r := json.loads(p.read_text()))["condition"] == "solo_on")
    row[field] = value
    path.write_text(json.dumps(row))
    audit = audit_run(output, require_complete=False)
    assert not audit["integrity_ok"]
    assert audit["prefix_budget"]["unverifiable"] > 0

@pytest.mark.parametrize("stage", ["solo", "online"])
def test_cut_integrity_errors_stop_the_standard_runners(tmp_path, monkeypatch, stage):
    def invalid(*args, **kwargs):
        raise PrefixIntegrityError("original token prefix differs")

    monkeypatch.setattr("handoff.runner.cut_trace", invalid)
    with pytest.raises(PrefixIntegrityError, match="original token"):
        run(CONFIG, DATA, tmp_path, "mock", stage, both_directions=stage == "online")
