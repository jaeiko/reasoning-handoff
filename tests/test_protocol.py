import copy
import json
from pathlib import Path

import pytest

from handoff.backend import MockBackend, MockTokenizer
from handoff.core import (
    MODELS,
    cut_trace,
    extract_answer,
    make_prompt,
    output_audit,
    parse_trace,
    question_prompt,
    score,
)
from handoff.data import load_items, prepare
from handoff.report import paired_bootstrap, summarize
from handoff.runner import evaluation, run, validate_config


ROOT = Path(__file__).parents[1]


@pytest.mark.parametrize("key", list(MODELS))
def test_closed_prefix_and_thinking_switch(key):
    spec = MODELS[key]
    tokenizer = MockBackend(spec).tokenizer
    prompt = make_prompt(tokenizer, spec, "A question", False, "A source sentence.")
    assert prompt.index("A source sentence.") < prompt.rindex(spec.closing)
    assert prompt.rstrip().endswith(spec.closing)
    if spec.family == "gemma4":
        assert "<|think|>" not in prompt
    assert make_prompt(tokenizer, spec, "A question", True) != make_prompt(
        tokenizer, spec, "A question", False
    )


@pytest.mark.parametrize("key", ["qwen35_2b", "gemma4_e2b"])
def test_only_trace_is_handed_off(key):
    spec = MODELS[key]
    backend = MockBackend(spec)
    prompt = make_prompt(backend.tokenizer, spec, "Question", True)
    output = backend.generate(prompt, 1000, 0, {})
    trace = parse_trace(output["ids"], backend.tokenizer, spec, prompt)
    assert trace["status"] == "complete"
    assert "<answer>" not in trace["text"]
    assert trace["answer_text"] == "<answer>A</answer>"
    for ratio in [0.25, 0.5, 0.75, 1.0]:
        cut = cut_trace(trace["ids"], backend.tokenizer, ratio)
        assert cut["text"] == backend.tokenizer.decode(trace["ids"][: cut["tokens"]])
        assert cut["actual_ratio"] == cut["tokens"] / len(trace["ids"])


def test_unclosed_donor_not_accepted_as_complete():
    spec = MODELS["qwen35_2b"]
    tokenizer = MockTokenizer()
    ids = tokenizer.encode("unfinished reasoning")
    assert parse_trace(ids, tokenizer, spec, "<think>\n")["status"] == "unclosed"
    assert parse_trace(ids, tokenizer, spec, "<think>\n", True)["status"] == "partial"


def test_multibyte_cut_does_not_inject_replacement_character():
    tokenizer = MockTokenizer()
    cut = cut_trace(tokenizer.encode("A한글문장"), tokenizer, 0.5, "token")
    assert "\ufffd" not in cut["text"]


def test_tags_and_gold_not_placed_in_prompt():
    item = {"question": "Which letter?", "answer": "SECRET_GOLD", "solution": "SECRET_SOLUTION"}
    assert "SECRET" not in question_prompt(item)
    with pytest.raises(ValueError):
        make_prompt(MockTokenizer(), MODELS["qwen35_2b"], "Question", False, "<think>attack")


def test_rethinking_and_extra_prose_detected():
    assert not output_audit("<think>x</think><answer>A</answer>")["strict_answer_only"]
    assert not output_audit("Let me reason. <answer>A</answer>")["strict_answer_only"]
    assert output_audit("<answer>A</answer>")["strict_answer_only"]
    assert extract_answer("<answer>A</answer><answer>B</answer>") is None


@pytest.mark.parametrize(
    "output,gold,kind,expected",
    [
        ("062", "62", "integer", True),
        ("62.0", "62", "integer", False),
        ("A or B", "A", "choice", False),
        ("(A)", "A", "choice", True),
        ("1", "1", "choice", True),
        ("1,200", "1200", "number", True),
        (None, "A", "choice", False),
        ("x/2", ["x/2"], "olympiad", None),
    ],
)
def test_scoring(output, gold, kind, expected):
    assert score(output, gold, kind) is expected


def test_paired_bootstrap_resamples_questions():
    result = paired_bootstrap([0.5, -0.5], repetitions=1000)
    assert result["n_questions"] == 2
    assert result["mean"] == 0
    assert result["ci95"] == [-0.5, 0.5]


def test_mock_pipeline_resume_online_and_summary(tmp_path):
    cfg = ROOT / "configs/pilot_qwen35.json"
    data = ROOT / "tests/fixtures/synthetic.jsonl"
    run(cfg, data, tmp_path, "mock", "all")
    records = list((tmp_path / "records").glob("*.json"))
    assert len(records) == 28  # 2問 × (4 solo + 8 cross + 2 self)
    snapshots = {p: p.stat().st_mtime_ns for p in records}
    run(cfg, data, tmp_path, "mock", "all")
    assert snapshots == {p: p.stat().st_mtime_ns for p in records}
    with pytest.raises(ValueError, match="모의 결과"):
        summarize(tmp_path)
    summarize(tmp_path, True)
    groups = json.loads((tmp_path / "summary.json").read_text())["groups"]
    assert all(g["mean_seconds"] is None for g in groups)
    assert all(
        g["paired_vs_solo_off"]["n_questions"] == 2 for g in groups if g["condition"] == "handoff"
    )
    run(cfg, data, tmp_path, "mock", "online", provider="qwen35_2b", receiver="qwen35_4b")
    assert len(list((tmp_path / "records").glob("*.json"))) == 38
    changed = json.loads(cfg.read_text())
    changed["seeds"] = [18]
    new_path = tmp_path / "changed.json"
    new_path.write_text(json.dumps(changed))
    with pytest.raises(ValueError, match="기존 실행과 다릅니다"):
        run(new_path, data, tmp_path, "mock", "all")


def test_duplicate_ids_and_config_typos_rejected(tmp_path):
    data = ROOT / "tests/fixtures/synthetic.jsonl"
    path = tmp_path / "items.jsonl"
    line = data.read_text().splitlines()[0]
    path.write_text(line + "\n" + line)
    with pytest.raises(ValueError, match="중복"):
        load_items(path)
    cfg = json.loads((ROOT / "configs/pilot_qwen35.json").read_text())
    wrong = copy.deepcopy(cfg)
    wrong["effort"] = "minimal"
    with pytest.raises(ValueError, match="설정 키"):
        validate_config(wrong)


def test_bbh_pilot_and_evaluation_disjoint(monkeypatch, tmp_path):
    monkeypatch.setattr(
        "handoff.data.download",
        lambda url: json.dumps(
            {"examples": [{"input": f"Question {i}", "target": "Yes"} for i in range(100)]}
        ),
    )
    pilot, final = tmp_path / "pilot.jsonl", tmp_path / "final.jsonl"
    prepare("bbh", pilot, 20, 42, "pilot", "web_of_lies")
    prepare("bbh", final, 20, 42, "evaluation", "web_of_lies")
    assert not {x["id"] for x in load_items(pilot)} & {x["id"] for x in load_items(final)}


def test_rethinking_not_hidden_by_special_token_removal():
    output = {"text": "<answer>A</answer>", "raw_text": "<think>hidden</think><answer>A</answer>"}
    result = evaluation(output, {"answer": "A", "kind": "choice"})
    assert result["correct"]
    assert result["reasoning_marker_generated"]
    assert not result["strict_answer_only"]


def test_invalid_trace_is_counted_as_system_failure(tmp_path):
    config = json.loads((ROOT / "configs/pilot_qwen35.json").read_text())
    config["provider_max_new_tokens"] = 2
    cfg = tmp_path / "config.json"
    cfg.write_text(json.dumps(config))
    output = tmp_path / "run"
    run(cfg, ROOT / "tests/fixtures/synthetic.jsonl", output, "mock", "all")
    summarize(output, True)
    groups = json.loads((output / "summary.json").read_text())["groups"]
    for group in groups:
        if group["condition"] in ("handoff", "self"):
            assert group["invalid_source"] == 2
            assert group["accuracy"] == 0
            assert group["n_questions"] == 2


def test_missing_row_blocks_accuracy_and_repeated_seeds_not_independent(tmp_path):
    config = json.loads((ROOT / "configs/pilot_qwen35.json").read_text())
    config["seeds"] = [17, 29]
    cfg = tmp_path / "config.json"
    cfg.write_text(json.dumps(config))
    output = tmp_path / "run"
    run(cfg, ROOT / "tests/fixtures/synthetic.jsonl", output, "mock", "all")
    summarize(output, True)
    groups = json.loads((output / "summary.json").read_text())["groups"]
    for group in groups:
        if group["condition"] == "handoff":
            assert group["n_records"] == 4
            assert group["paired_vs_solo_off"]["n_questions"] == 2
    record = next((output / "records").glob("*.json"))
    removed = json.loads(record.read_text())
    record.unlink()
    summarize(output, True)
    groups = json.loads((output / "summary.json").read_text())["groups"]
    incomplete = [g for g in groups if not g["complete_group"]]
    assert len(incomplete) == 1
    assert incomplete[0]["condition"] == removed["condition"]
    assert incomplete[0]["accuracy"] is None


def test_olympiad_never_reports_unverified_scores():
    assert score(None, ["2"], "olympiad") is None
    assert score("2", ["2"], "olympiad") is None

@pytest.mark.parametrize("stage", ["solo", "online"])
def test_broken_cut_is_not_a_measured_attempt(tmp_path, monkeypatch, stage):
    def invalid(*args):
        raise ValueError("invalid original tokens")

    monkeypatch.setattr("handoff.runner.cut_trace", invalid)
    pair = {"provider": "qwen35_2b", "receiver": "qwen35_4b"} if stage == "online" else {}
    with pytest.raises(ValueError, match="invalid original tokens"):
        run(ROOT / "configs/pilot_qwen35.json", ROOT / "tests/fixtures/synthetic.jsonl",
            tmp_path, "mock", stage, **pair)


def test_numeric_surface_distinguishes_operands_and_signed_values():
    from handoff.core import exposure_flag

    assert exposure_flag("2000 - 117", "117", "integer")
    assert exposure_flag("2000-117", "117", "integer")
    assert not exposure_flag("The answer is - 117", "117", "integer")
    assert exposure_flag("The answer is − 117", "-117", "integer")
