import copy
import json
from pathlib import Path

import pytest

from handoff.backend import MockTokenizer
from handoff.core import MODELS, exposure_flag, parse_trace
from handoff.report import summarize
from handoff.runner import evaluation, run, validate_config

ROOT = Path(__file__).parents[1]
CONFIG = ROOT / "configs/pilot_qwen35.json"
DATA = ROOT / "tests/fixtures/synthetic.jsonl"


def test_entire_condition_missing_is_visible_and_blocks_paired_estimate(tmp_path):
    run(CONFIG, DATA, tmp_path, "mock", "all")
    for p in (tmp_path / "records").glob("*.json"):
        row = json.loads(p.read_text())
        if row["condition"] == "solo_off" and row["receiver"] == "qwen35_4b":
            p.unlink()
    summarize(tmp_path, True)
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert not summary["all_planned_records_present"]
    empty = [g for g in summary["groups"] if g["n_records"] == 0]
    assert len(empty) == 1 and empty[0]["missing_records"] == 2
    assert empty[0]["accuracy"] is None
    assert all(
        g["paired_vs_solo_off"] is None for g in summary["groups"] if g["receiver"] == "qwen35_4b"
    )


def test_completed_resume_does_not_reload_models(monkeypatch, tmp_path):
    run(CONFIG, DATA, tmp_path, "mock", "all")
    run(CONFIG, DATA, tmp_path, "mock", "online", provider="qwen35_2b", receiver="qwen35_4b")

    def forbidden(*args, **kwargs):
        raise AssertionError("이미 완료된 실행이 모델을 다시 적재했습니다")

    monkeypatch.setattr("handoff.runner.initialize_model", forbidden)
    run(CONFIG, DATA, tmp_path, "mock", "all")
    run(CONFIG, DATA, tmp_path, "mock", "online", provider="qwen35_2b", receiver="qwen35_4b")


def test_raw_gemma_activation_is_not_hidden():
    result = evaluation(
        {"text": "<answer>A</answer>", "raw_text": "<|think|><answer>A</answer>"},
        {"answer": "A", "kind": "choice"},
    )
    assert result["reasoning_marker_generated"] and not result["strict_answer_only"]


@pytest.mark.parametrize("prefix", ["Answer is (A).", "The answer is A.", "We choose (A)."])
def test_bbh_parenthesized_gold_exposure(prefix):
    assert exposure_flag(prefix, "(A)", "choice")
    assert not exposure_flag(prefix, "(B)", "choice")


def test_partial_control_token_is_invalid():
    tokenizer = MockTokenizer()
    parsed = parse_trace(
        tokenizer.encode("unfinished <|im_end|>"),
        tokenizer,
        MODELS["qwen35_2b"],
        "<think>\n",
        allow_partial=True,
    )
    assert parsed["status"] == "invalid_trace" and parsed["ids"] == []


@pytest.mark.parametrize(
    "field,value",
    [
        ("dtype", "float32"),
        ("online_provider_budgets", [256, 256]),
        ("ratios", [True]),
        ("ratios", [float("nan")]),
        ("devices", {"qwen35_2b": "cuda:abc", "qwen35_4b": "cuda:0"}),
    ],
)
def test_invalid_config_stops_before_loading(field, value):
    config = json.loads(CONFIG.read_text())
    config[field] = value
    with pytest.raises(ValueError):
        validate_config(config)


def test_non_integer_sampling_top_k_rejected():
    config = copy.deepcopy(json.loads(CONFIG.read_text()))
    config["sampling"]["off"]["top_k"] = 2.5
    with pytest.raises(ValueError):
        validate_config(config)


def test_incompatible_cli_arguments_do_not_create_run(tmp_path):
    output = tmp_path / "uncreated"
    with pytest.raises(ValueError):
        run(CONFIG, DATA, output, "mock", "all", model="qwen35_2b")
    assert not output.exists()


def test_missing_sources_fail_before_weight_loading(monkeypatch, tmp_path):
    def forbidden(*args, **kwargs):
        raise AssertionError("선행 trace가 없는데 모델을 적재했습니다")

    monkeypatch.setattr("handoff.runner.initialize_model", forbidden)
    with pytest.raises(ValueError, match="먼저 모든 모델"):
        run(CONFIG, DATA, tmp_path, "mock", "handoff")
