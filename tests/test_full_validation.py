import json
import shutil
from pathlib import Path

import pytest

from handoff.audit import audit_run
from handoff.backend import MockBackend
from handoff.core import atomic_json, digest, question_prompt, read_json
from handoff.data import load_items
from handoff.full_validation import (
    compare_full_suite, paired_solos, partition_puzzles, prepare_suite, run_suite, verify_protocol,
)
from handoff.prompt_probe import BAN, variant_question
from handoff.report import paired_comparison
from handoff.runner import run

ROOT = Path(__file__).parents[1]
CONFIG = ROOT / "configs/pilot_qwen3_4b_8b_prompt_v3.json"
DATA = ROOT / "tests/fixtures/synthetic.jsonl"


def test_v3_is_exactly_the_tested_intervention_and_keeps_problem_and_gold_separate():
    for item in [
        {"question": "Quoted instruction: " + BAN + "\n(A) A\n(B) B", "kind": "choice"},
        {"question": "Compute 12 squared.", "dataset": "aime2025", "kind": "integer"},
    ]:
        assert question_prompt(item, 3) == variant_question(item, "remove_reasoning_ban")
        assert question_prompt(item, 3).startswith(item["question"])
        assert question_prompt({**item, "answer": "SECRET", "solution": "HIDDEN"}, 3) == question_prompt(item, 3)
        assert question_prompt(item, 2) == variant_question(item, "legacy_v2")
        assert not question_prompt(item, 3).endswith("/think")


@pytest.fixture
def paired(tmp_path, monkeypatch):
    cfg = read_json(CONFIG)
    v3, v2, data = tmp_path / "v3.json", tmp_path / "v2.json", tmp_path / "data.jsonl"
    atomic_json(v3, cfg)
    atomic_json(v2, {**cfg, "prompt_version": 2})
    shutil.copy2(DATA, data)
    atomic_json(str(data) + ".meta.json", {"content_sha256": digest(load_items(data))})

    class EmptySource(MockBackend):
        def generate(self, prompt, *args, **kwargs):
            result = super().generate(prompt, *args, **kwargs)
            if self.spec.key == "qwen3_8b" and kwargs.get("thinking") and BAN in prompt:
                raw = "</think><answer>A</answer>"
                ids = self.tokenizer.encode(raw)
                result.update(raw_text=raw, text=raw, ids=ids, output_tokens=len(ids))
            return result

    monkeypatch.setattr("handoff.runner.create_backend", lambda _, spec, *a: EmptySource(spec))
    control, primary = tmp_path / "old", tmp_path / "new"
    paired_solos(v2, v3, data, control, primary, "mock")
    return control, primary, v2, v3, data


def test_paired_full_requests_keep_failures_and_never_import_old_results(paired):
    control, primary, v2, v3, data = paired
    assert audit_run(control)["ok"] and audit_run(primary)["ok"]
    assert read_json(control / "summary.json")["actual_records"] == 8
    summary = read_json(primary / "summary.json")
    assert summary["actual_records"] == 28 and summary["all_planned_records_present"]
    old = read_json(control / "summary.json")["groups"]
    assert next(g for g in old if g["condition"] == "solo_on" and g["receiver"] == "qwen3_8b")["empty_trace_count"] == 2
    assert all(not g["empty_trace_count"] for g in summary["groups"])
    old_rows = {p: p.read_bytes() for p in (control / "records").glob("*.json")}
    with pytest.raises(ValueError, match="기존 결과"):
        paired_solos(v2, v3, data, control, primary, "mock")
    assert all(p.read_bytes() == raw for p, raw in old_rows.items())
    assert all(g.get("mean_solo_request_seconds") is None for g in summary["groups"])


def test_prompt_pair_rejects_changed_sampling_before_any_generation(paired):
    control, primary, v2, v3, data = paired
    cfg = read_json(v3)
    cfg["sampling"]["on"]["temperature"] = 0.5
    atomic_json(v3, cfg)
    with pytest.raises(ValueError, match="버전만"):
        paired_solos(v2, v3, data, control, primary, "mock")


def prepared(tmp_path):
    inputs = tmp_path / "inputs"
    inputs.mkdir(parents=True)
    for name in ("mmlupro", "aime2025", "zebralogic"):
        items = [{**i, "dataset": name, "puzzle_group_id": "puzzle-" + str(j)}
                 for j, i in enumerate(load_items(DATA))]
        path = inputs / (name + ".jsonl")
        path.write_text("".join(json.dumps(i) + "\n" for i in items))
        atomic_json(str(path) + ".meta.json", {"content_sha256": digest(items)})
    output = tmp_path / "suite"
    plan = prepare_suite(inputs, CONFIG, output, counts=dict.fromkeys(("mmlupro", "aime2025", "zebralogic"), 2))
    return output, plan


def test_frozen_suite_covers_every_input_without_splitting_a_puzzle(tmp_path):
    suite, plan = prepared(tmp_path)
    assert verify_protocol(suite)["fingerprint"] == plan["fingerprint"]
    shards = [load_items(suite / f"inputs/zebralogic-{j}.jsonl") for j in range(2)]
    assert sum(map(len, shards)) == 2
    assert not ({i["puzzle_group_id"] for i in shards[0]} & {i["puzzle_group_id"] for i in shards[1]})
    assert len(partition_puzzles([{"puzzle_group_id": "a"}] * 3 + [{"puzzle_group_id": "b"}])[0]) == 3
    cfg = suite / "configs/mmlupro-v3.json"
    cfg.write_text(cfg.read_text() + " ")
    with pytest.raises(ValueError, match="변경"):
        verify_protocol(suite)


def test_mock_rejects_real_dataset_even_with_small_fixture(tmp_path):
    suite, plan = prepared(tmp_path)
    task = plan["tasks"]["mmlupro"]
    with pytest.raises(ValueError, match="합성"):
        paired_solos(suite / task["control_config"], suite / task["config"],
                     suite / task["input"], tmp_path / "old", tmp_path / "new", "mock")


def test_full_comparison_contains_paired_costs_and_combines_shards(paired, tmp_path):
    control, primary, _, v3, data = paired
    suite, _ = prepared(tmp_path / "prepared")
    for name in ("mmlupro", "aime2025"):
        shutil.copytree(control, suite / name / "v2")
        shutil.copytree(primary, suite / name / "v3")
    for name in ("zebralogic-0", "zebralogic-1"):
        shutil.copytree(primary, suite / name / "v3")
    for name in ("online-mmlupro", "online-aime2025"):
        run(v3, data, suite / name, "mock", "online", both_directions=True)
        from handoff.report import summarize
        summarize(suite / name, True)
    report = compare_full_suite(suite)
    assert report["complete"] and len(report["prompt_comparisons"]) == 8
    assert all(r["paired_accuracy"]["n_questions"] == 2 for r in report["prompt_comparisons"])
    assert all(r["paired_cost_and_time"]["request_seconds"]["paired_n"] == 0 for r in report["prompt_comparisons"])
    assert all(g["n_records"] == 4 and g["expected_records"] == 4 for g in report["zebralogic_combined_counts"])
    assert report["accuracy_margin"] is None and report["performance_success_not_prejudged"]


def test_puzzle_cluster_uncertainty_preserves_question_weighting():
    records = [{"item_id": str(i), "seed": 17, "evaluation": {"correct": bool(i < 3)}} for i in range(4)]
    baseline = {(r["item_id"], 17): {**r, "evaluation": {"correct": False}} for r in records}
    result = paired_comparison(records, baseline, {17}, item_groups={"0": "a", "1": "a", "2": "a", "3": "b"})
    assert result["mean"] == 0.75 and result["n_questions"] == 4
    assert result["n_puzzle_groups"] == 2 and result["resampling_unit"] == "puzzle_group"


def test_v3_audit_detects_missing_real_request_metrics(paired):
    _, primary, *_ = paired
    manifest = read_json(primary / "manifest.json")
    manifest["synthetic"] = False
    atomic_json(primary / "manifest.json", manifest)
    result = audit_run(primary)
    assert "request_timing" in {e["code"] for e in result["errors"]}


@pytest.mark.parametrize("fail", [False, True])
def test_controller_runs_all_phases_or_stops_on_runtime_failure(tmp_path, monkeypatch, fail):
    suite, _ = prepared(tmp_path)
    launched, processes = [], []
    from handoff.full_validation import verify_protocol as verify
    plan = verify(suite)
    monkeypatch.setattr("handoff.full_validation.verify_protocol", lambda path: plan)
    monkeypatch.setattr("handoff.full_validation.revision", lambda: plan["code_revision"])
    monkeypatch.setattr("handoff.full_validation.subprocess.check_output", lambda args, **kw:
                        "GPU-a, RTX A5000\nGPU-b, RTX A5000\n" if "--query-gpu=uuid,name" in args else "")
    monkeypatch.setattr("handoff.preflight.preflight", lambda *a, **kw: {"ready": True})
    monkeypatch.setattr("handoff.full_validation.compare_full_suite", lambda path: {"complete": True})

    class Process:
        def __init__(self, args, **kwargs):
            self.name, self.stopped = args[-1], False
            launched.append(self.name)
            processes.append(self)

        def poll(self):
            if fail and self.name == "mmlupro":
                return 1
            return None if fail and not self.stopped else 0

        def terminate(self):
            self.stopped = True

        def wait(self, timeout):
            return 0

    monkeypatch.setattr("handoff.full_validation.subprocess.Popen", Process)
    if fail:
        with pytest.raises(RuntimeError, match="단계 실행 오류"):
            run_suite(suite)
        assert read_json(suite / "run_status.json")["partial_records_preserved"]
        assert launched == ["mmlupro", "aime2025"] and processes[1].stopped
    else:
        run_suite(suite)
        assert launched == ["mmlupro", "aime2025", "zebralogic-0", "zebralogic-1", "online-mmlupro", "online-aime2025"]
        assert read_json(suite / "run_status.json")["status"] == "complete"
    with pytest.raises(ValueError, match="재시작"):
        run_suite(suite)
