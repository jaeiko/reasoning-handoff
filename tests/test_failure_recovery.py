import json
from pathlib import Path

import pytest

from handoff.audit import audit_run
from handoff.backend import ContextBudgetError, MockBackend
from handoff.readiness import check_solo
from handoff.report import summarize
from handoff.runner import run


ROOT = Path(__file__).parents[1]


@pytest.mark.parametrize("failure", ["empty", "token_limit"])
def test_source_failure_keeps_all_planned_cases_and_scores_empty_trace_answer(
    tmp_path, monkeypatch, failure,
):
    config = json.loads((ROOT / "configs/pilot_qwen35_v2.json").read_text())
    config["source_failure_policy"] = "record"
    config["fit_context"] = True
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(config))
    output = tmp_path / "run"

    class FailingSource(MockBackend):
        def generate(self, prompt, *args, **kwargs):
            result = super().generate(prompt, *args, **kwargs)
            if self.spec.key == config["models"][0] and kwargs.get("thinking"):
                raw = self.spec.closing + "<answer>A</answer>" if failure == "empty" else "Unfinished."
                result.update(
                    raw_text=raw, text=raw, ids=self.tokenizer.encode(raw),
                    output_tokens=len(self.tokenizer.encode(raw)),
                    finish_reason="answer_closed" if failure == "empty" else "length",
                )
            return result

    monkeypatch.setattr("handoff.runner.create_backend", lambda _, spec, *a: FailingSource(spec))
    run(config_path, ROOT / "tests/fixtures/synthetic.jsonl", output, "mock", "all")
    readiness = check_solo(output)
    assert readiness["ready_for_handoff"] and not readiness["blockers"]
    assert readiness["sample_failures"]
    report = audit_run(output)
    assert report["ok"] and report["actual_records"] == report["expected_records"] == 28
    assert report["counts"]["invalid_source_records"] == 10
    records = [json.loads(path.read_text()) for path in (output / "records").glob("*.json")]
    sources = [r for r in records if r["condition"] == "solo_on" and r["receiver"] == config["models"][0]]
    assert all(r["trace"]["status"] == ("empty" if failure == "empty" else "unclosed") for r in sources)
    assert sum(r["evaluation"]["correct"] for r in sources) == (1 if failure == "empty" else 0)
    assert all(r["evaluation"]["correct"] is False for r in records if r["status"] == "invalid_source")
    summarize(output, True)
    summary = json.loads((output / "summary.json").read_text())
    assert summary["all_planned_records_present"]
    assert "mean_offline_uncached_generation_seconds" in (output / "summary.csv").read_text().splitlines()[0]
    assert all(g["n_questions_evaluated"] == 2 for g in summary["groups"])
    for group in summary["groups"]:
        if group["condition"] == "handoff" and group["provider"] == config["models"][0]:
            assert group["accuracy"] == 0 and group["paired_vs_solo_off"]["n_questions"] == 2


def test_receiver_context_failure_records_case_and_continues(tmp_path, monkeypatch):
    config = json.loads((ROOT / "configs/pilot_qwen35_v2.json").read_text())
    config["source_failure_policy"] = "record"
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(config))

    class LongPrefix(MockBackend):
        def generate(self, prompt, *args, **kwargs):
            if "\nFirst compare" in prompt:
                raise ContextBudgetError("Fixture context is full")
            return super().generate(prompt, *args, **kwargs)

    monkeypatch.setattr("handoff.runner.create_backend", lambda _, spec, *a: LongPrefix(spec))
    output = tmp_path / "run"
    run(config_path, ROOT / "tests/fixtures/synthetic.jsonl", output, "mock", "all")
    report = audit_run(output)
    assert report["ok"] and report["actual_records"] == 28
    records = [json.loads(path.read_text()) for path in (output / "records").glob("*.json")]
    assert any(r.get("reason") == "receiver_context_limit" for r in records)


def test_missing_solo_still_blocks_recovery_before_loading_models(tmp_path, monkeypatch):
    config = json.loads((ROOT / "configs/pilot_qwen35_v2.json").read_text())
    config["source_failure_policy"] = "record"
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config))
    monkeypatch.setattr("handoff.runner.initialize_model", lambda *a, **k: pytest.fail("loaded"))
    with pytest.raises(ValueError, match="solo 준비 검사 실패"):
        run(path, ROOT / "tests/fixtures/synthetic.jsonl", tmp_path / "run", "mock", "handoff")
