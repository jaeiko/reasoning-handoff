import copy
import csv
import json
from pathlib import Path

import pytest

from handoff.audit import audit_run
from handoff.cli import main
from handoff.contracts import answer_domain, answer_value_valid, choice_labels
from handoff.core import evaluate_output, exposure_flag, question_prompt
from handoff.exposure import exposure_audit
from handoff.readiness import check_solo
from handoff.report import export_review, summarize
from handoff.runner import run, validate_config


ROOT = Path(__file__).parents[1]
CONFIG = ROOT / "configs/pilot_qwen35_v2.json"
DATA = ROOT / "tests/fixtures/synthetic.jsonl"


def item():
    return {"id": "example/1", "dataset": "mmlupro", "kind": "choice",
            "question": "Which is correct?\n(A) alpha\n(B) beta\n(H) eta",
            "answer": "B", "solution": "SECRET_SOLUTION"}


def test_prompt_and_constrained_domains_never_read_gold():
    a = item()
    b = {**a, "answer": "SECRET_GOLD", "solution": "ANOTHER_SECRET"}
    assert answer_domain(a) == answer_domain(b) == {"kind": "choice", "labels": ["A", "B", "H"]}
    assert question_prompt(a, 2) == question_prompt(b, 2)
    assert "SECRET" not in question_prompt(a, 2)
    assert question_prompt(a, 1).endswith("Return your final answer as <answer>...</answer>.")
    assert question_prompt(a, 1) != question_prompt(a, 2)
    assert "not the option text" in question_prompt(a, 2)


def test_public_aime_domain_and_numeric_arc_labels():
    assert answer_domain({"dataset": "aime2024", "kind": "integer", "answer": "SECRET"}) == {
        "kind": "integer_range", "minimum": 0, "maximum": 999,
    }
    arc = {**item(), "question": "Question\n(1) first\n(2) second", "answer": "2"}
    assert choice_labels(arc) == ["1", "2"]
    assert answer_value_valid("2", arc) and not answer_value_valid("16", arc)
    with pytest.raises(ValueError, match="라벨"):
        answer_domain({**item(), "question": "Question without choices"})
    with pytest.raises(ValueError, match="지원"):
        answer_domain({"kind": "number", "dataset": "gsm8k"})


@pytest.mark.parametrize("field,value", [
    ("prompt_version", True), ("prompt_version", 2.0), ("prompt_version", 4),
    ("answer_policy", "automatic_repair"),
])
def test_protocol_settings_reject_ambiguous_values(field, value):
    config = json.loads(CONFIG.read_text())
    config[field] = value
    with pytest.raises(ValueError):
        validate_config(config)


@pytest.mark.parametrize("text", [
    "So that would be H. But let me check the options again.",
    "The correct option is H.", "The answer should be (H).",
    r"Final Answer: \boxed{H}", r"\boxed{\text{(H)}}",
    "<answer>H</answer>", "We choose option H.",
])
def test_observed_answer_exposure_is_caught_with_verifiable_offsets(text):
    result = exposure_audit(text, "H", "choice")
    assert result["gold_surface_match"] and result["gold_selection_candidate"]
    assert exposure_flag(text, "(H)", "choice")
    assert not exposure_flag(text, "B", "choice")
    for evidence in result["evidence"]:
        assert text[evidence["start_char"]:evidence["end_char"]] == evidence["text"]
    assert result["human_review_required"] and not result["absence_proven"]


def test_references_are_not_claimed_to_prove_semantic_exposure_or_its_absence():
    result = exposure_audit("Option H is false. (H) is a distractor.", "H", "choice")
    assert result["gold_surface_match"] and not result["gold_selection_candidate"]
    unknown = exposure_audit("The commutator is the identity.", "H", "choice")
    assert unknown["status"] == "unresolved" and unknown["human_review_required"]
    assert not unknown["absence_proven"]


@pytest.mark.parametrize("text", [
    "Reasoning before <answer>B</answer>",
    r"\boxed{B}", "<answer>16</answer>",
    "<answer>B</answer><answer>A</answer>",
    "<think>hidden</think><answer>B</answer>",
])
def test_strict_protocol_cannot_credit_explanations_missing_tags_or_invalid_labels(text):
    output = {"text": text, "raw_text": text, "finish_reason": "eos"}
    result = evaluate_output(output, item(), strict=True)
    assert not result["output_contract_valid"] and not result["correct"]


def test_legacy_scoring_and_raw_hidden_marker_detection_are_preserved():
    output = {"text": "Explanation <answer>B</answer>",
              "raw_text": "Explanation <answer>B</answer>", "finish_reason": "eos"}
    assert evaluate_output(output, item())["correct"]
    assert not evaluate_output(output, item(), strict=True)["correct"]
    clean = {"text": "<answer>B</answer>", "raw_text": "<answer>B</answer><|im_end|>",
             "finish_reason": "eos"}
    assert evaluate_output(clean, item(), strict=True)["output_contract_valid"]
    clean["raw_text"] = "<think>hidden</think><answer>B</answer>"
    assert not evaluate_output(clean, item(), strict=True)["output_contract_valid"]


@pytest.fixture
def v2_solos(tmp_path):
    run(CONFIG, DATA, tmp_path, "mock", "solo")
    return tmp_path


def test_v2_pipeline_keeps_wrong_answers_but_enforces_contract_and_exports_solo_cuts(v2_solos):
    assert check_solo(v2_solos)["ready_for_handoff"]
    rows = [json.loads(p.read_text()) for p in (v2_solos / "records").glob("*.json")]
    assert len(rows) == 8 and sum(r["evaluation"]["correct"] for r in rows) == 4
    assert all(r["evaluation"]["output_contract_valid"] for r in rows)
    export_review(v2_solos)
    with (v2_solos / "trace_review.csv").open(encoding="utf-8-sig", newline="") as f:
        review = list(csv.DictReader(f))
    assert sum(r["review_scope"] == "source_cut" for r in review) == 16
    assert sum(r["review_scope"] == "generation" for r in review) == 8
    assert all(r["human_answer_exposure"] == "" for r in review)
    run(CONFIG, DATA, v2_solos, "mock", "handoff")
    run(CONFIG, DATA, v2_solos, "mock", "online", provider="qwen35_4b", receiver="qwen3_8b")
    assert audit_run(v2_solos)["ok"]
    summarize(v2_solos, True)
    summary = json.loads((v2_solos / "summary.json").read_text())
    assert summary["summary_schema_version"] == 3 and summary["answer_policy"] == "finite"
    assert all(g["output_contract_failures"] == 0 for g in summary["groups"])


@pytest.mark.parametrize("mutation,code", [
    ("answer_value_valid", "output_contract"),
    ("strict_answer_only", "output_contract"),
    ("domain", "answer_constraint"),
    ("exposure", "exposure"),
    ("source_cut", "source_cut"),
])
def test_v2_audit_recomputes_new_diagnostics(v2_solos, mutation, code):
    path, row = next((p, r) for p in (v2_solos / "records").glob("*.json")
                     if (r := json.loads(p.read_text()))["condition"] == "solo_on")
    if mutation == "domain":
        row["generation"]["answer_constraint"]["domain"]["labels"] = ["H"]
    elif mutation == "exposure":
        row["cuts"]["0.25"]["exposure"]["gold_surface_match"] = True
    elif mutation == "source_cut":
        row["cuts"]["0.25"]["token_ids"][0] += 1
    else:
        row["evaluation"][mutation] = False
    path.write_text(json.dumps(row))
    assert code in {e["code"] for e in audit_run(v2_solos)["errors"]}


def test_incomplete_sources_block_handoffs_before_weight_loading(tmp_path, monkeypatch):
    config = json.loads(CONFIG.read_text())
    config["provider_max_new_tokens"] = 20
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config))
    directory = tmp_path / "run"
    run(path, DATA, directory, "mock", "solo")
    result = check_solo(directory)
    assert not result["ready_for_handoff"]
    assert "unclosed_source" in {b["code"] for b in result["blockers"]}
    monkeypatch.setattr("handoff.runner.initialize_model", lambda *a, **k: pytest.fail("loaded"))
    with pytest.raises(ValueError, match="solo 준비 검사"):
        run(path, DATA, directory, "mock", "handoff")
    with pytest.raises(SystemExit) as exc:
        main(["check-solo", str(directory)])
    assert exc.value.code == 2


def test_missing_solos_do_not_pass_the_readiness_gate(v2_solos):
    next((v2_solos / "records").glob("*.json")).unlink()
    assert "missing_solo" in {b["code"] for b in check_solo(v2_solos)["blockers"]}


def test_removing_a_plan_case_cannot_shrink_the_readiness_denominator(v2_solos):
    path = next((v2_solos / "records").glob("*.json"))
    plan_path = v2_solos / "plan.json"
    plan = json.loads(plan_path.read_text())
    plan["cases"].pop(path.stem)
    path.unlink()
    plan_path.write_text(json.dumps(plan))
    result = check_solo(v2_solos)
    assert result["expected_solo_records"] == 8
    assert not result["ready_for_handoff"]
    assert "incomplete_solo_plan" in {b["code"] for b in result["blockers"]}


def test_corrupt_record_integrity_fails_closed_with_readiness_report(v2_solos):
    next((v2_solos / "records").glob("*.json")).write_text("{")
    result = check_solo(v2_solos)
    assert not result["ready_for_handoff"]
    assert result["blockers"][0]["code"] == "record_integrity"


@pytest.mark.parametrize("target", ["run_config.json", "inputs/items.jsonl"])
def test_readiness_cannot_overwrite_input_snapshots(v2_solos, target):
    with pytest.raises(ValueError, match="덮어쓸"):
        check_solo(v2_solos, output=v2_solos / target)


def test_finite_domain_failures_happen_before_creating_run(tmp_path):
    data = tmp_path / "invalid.jsonl"
    value = copy.deepcopy(item())
    value["kind"] = "number"
    data.write_text(json.dumps(value) + "\n")
    with pytest.raises(ValueError, match="지원"):
        run(CONFIG, data, tmp_path / "uncreated", "transformers", "solo")
    assert not (tmp_path / "uncreated").exists()
