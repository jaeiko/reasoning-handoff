import copy
import contextlib
import dataclasses
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from handoff.backend import MockBackend, MockTokenizer, TransformersBackend
from handoff.core import MAX_MODEL_PARAMETERS, MODELS, exposure_flag, parse_trace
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
    run(CONFIG, DATA, tmp_path, "mock", "online", provider="qwen35_4b", receiver="qwen3_8b")

    def forbidden(*args, **kwargs):
        raise AssertionError("이미 완료된 실행이 모델을 다시 적재했습니다")

    monkeypatch.setattr("handoff.runner.initialize_model", forbidden)
    run(CONFIG, DATA, tmp_path, "mock", "all")
    run(CONFIG, DATA, tmp_path, "mock", "online", provider="qwen35_4b", receiver="qwen3_8b")


def test_raw_gemma_activation_is_not_hidden():
    result = evaluation(
        {"text": "<answer>A</answer>", "raw_text": "<|think|><answer>A</answer>"},
        {"answer": "A", "kind": "choice"},
    )
    assert result["reasoning_marker_generated"] and not result["strict_answer_only"]


@pytest.mark.parametrize("prefix", ["Answer is (A).", "The answer is A.", "We choose (A)."])
def test_parenthesized_gold_exposure(prefix):
    assert exposure_flag(prefix, "(A)", "choice")
    assert not exposure_flag(prefix, "(B)", "choice")


def test_partial_control_token_is_invalid():
    tokenizer = MockTokenizer()
    parsed = parse_trace(
        tokenizer.encode("unfinished <|im_end|>"),
        tokenizer,
        MODELS["qwen35_4b"],
        "<think>\n",
        allow_partial=True,
    )
    assert parsed["status"] == "partial_invalid" and parsed["ids"] == []


@pytest.mark.parametrize(
    "field,value",
    [
        ("dtype", "float32"),
        ("online_provider_budgets", [256, 256]),
        ("ratios", [True]),
        ("ratios", [float("nan")]),
        ("devices", {"qwen35_4b": "cuda:abc", "qwen3_8b": "cuda:0"}),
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
        run(CONFIG, DATA, output, "mock", "all", model="qwen35_4b")
    assert not output.exists()


def test_missing_sources_fail_before_weight_loading(monkeypatch, tmp_path):
    def forbidden(*args, **kwargs):
        raise AssertionError("선행 trace가 없는데 모델을 적재했습니다")

    monkeypatch.setattr("handoff.runner.initialize_model", forbidden)
    with pytest.raises(ValueError, match="먼저 모든 모델"):
        run(CONFIG, DATA, tmp_path, "mock", "handoff")


@pytest.mark.parametrize("count", [8_190_735_360, MAX_MODEL_PARAMETERS, MAX_MODEL_PARAMETERS + 1])
def test_loaded_parameter_guard_accepts_nominal_8b_and_rejects_oversize(monkeypatch, count):
    """Exercise the real constructor guard with a weight-free loader and fake CUDA."""
    model = SimpleNamespace(
        parameters=lambda: [SimpleNamespace(numel=lambda: count)],
        generation_config=SimpleNamespace(to_dict=lambda: {}),
    )
    model.eval = lambda: model
    cuda = SimpleNamespace(
        is_available=lambda: True,
        device=lambda *_: contextlib.nullcontext(),
        is_bf16_supported=lambda: True,
        synchronize=lambda *_: None,
        get_device_name=lambda *_: "synthetic GPU",
    )
    monkeypatch.setitem(
        sys.modules,
        "torch",
        SimpleNamespace(
            cuda=cuda,
            bfloat16=object(),
            empty=lambda *a, **k: object(),
            __version__="synthetic",
        ),
    )
    monkeypatch.setitem(
        sys.modules,
        "transformers",
        SimpleNamespace(
            AutoTokenizer=SimpleNamespace(from_pretrained=lambda *a, **kw: MockTokenizer()),
            Qwen3ForCausalLM=SimpleNamespace(from_pretrained=lambda *a, **kw: model),
            __version__="synthetic",
        ),
    )
    if count > MAX_MODEL_PARAMETERS:
        with pytest.raises(RuntimeError, match="9B"):
            TransformersBackend(MODELS["qwen3_8b"])
    else:
        backend = TransformersBackend(MODELS["qwen3_8b"])
        assert backend.metadata["loaded_parameters"] == count


def test_registry_and_loader_share_the_parameter_limit(monkeypatch):
    config = json.loads(CONFIG.read_text())
    key = "qwen3_8b"
    monkeypatch.setitem(
        MODELS, key, dataclasses.replace(MODELS[key], parameters=MAX_MODEL_PARAMETERS)
    )
    validate_config(config)
    monkeypatch.setitem(
        MODELS,
        key,
        dataclasses.replace(
            MODELS[key],
            parameters=MAX_MODEL_PARAMETERS + 1,
        ),
    )
    with pytest.raises(ValueError, match="9B"):
        validate_config(config)


@pytest.mark.parametrize("closed", [True, False])
@pytest.mark.parametrize("online", [False, True])
def test_on_repetition_uses_full_generation_without_changing_answer_scoring(
    monkeypatch,
    tmp_path,
    closed,
    online,
):
    phrase = "Let me reconsider the exact same steps from the beginning. "

    class RepeatingBackend(MockBackend):
        def generate(self, prompt, max_new_tokens, seed, sampling, stop_think=False):
            output = super().generate(prompt, max_new_tokens, seed, sampling, stop_think)
            if prompt.rstrip().endswith("<think>"):
                raw = phrase * 10
                if closed:
                    raw += self.spec.closing + "<answer>A</answer>"
                output.update(
                    ids=self.tokenizer.encode(raw),
                    raw_text=raw,
                    text=raw,
                    output_tokens=len(self.tokenizer.encode(raw)),
                    finish_reason="stop" if closed else "length",
                )
            return output

    monkeypatch.setattr(
        "handoff.runner.create_backend", lambda name, spec, device, dtype: RepeatingBackend(spec)
    )
    options = {"provider": "qwen35_4b", "receiver": "qwen3_8b"} if online else {}
    run(CONFIG, DATA, tmp_path, "mock", "online" if online else "all", **options)
    rows = [json.loads(p.read_text()) for p in (tmp_path / "records").glob("*.json")]
    on = [r for r in rows if r["condition"] == ("online_solo_on" if online else "solo_on")]
    assert on
    assert all(r["evaluation"]["repetition_detected"] for r in on)
    assert all(r["evaluation"]["answer_format_valid"] == closed for r in on)
    assert all(r["evaluation"]["correct"] == (closed and r["item_id"] == "synthetic/1") for r in on)
    summarize(tmp_path, True)
    groups = json.loads((tmp_path / "summary.json").read_text())["groups"]
    on_groups = [g for g in groups if g["condition"] == on[0]["condition"]]
    # Online ON outputs have no saved `trace` object: count closure from their raw
    # generation, while preserving zero for truly unclosed reasoning.
    assert sum(g["trace_complete_count"] for g in on_groups) == (len(on) if closed else 0)
    assert sum(g["trace_completion_n"] for g in on_groups) == len(on)


@pytest.mark.parametrize("online", [False, True])
@pytest.mark.parametrize("all_flagged", [False, True])
def test_primary_and_filtered_paired_analysis_keep_their_own_consistent_denominators(
    tmp_path,
    online,
    all_flagged,
):
    config = json.loads(CONFIG.read_text())
    config["seeds"] = [17, 18]
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config))
    output = tmp_path / "run"
    options = {"provider": "qwen35_4b", "receiver": "qwen3_8b"} if online else {}
    run(path, DATA, output, "mock", "online" if online else "all", **options)
    condition = "online_handoff" if online else "handoff"
    for record in (output / "records").glob("*.json"):
        row = json.loads(record.read_text())
        if (
            row["condition"] == condition
            and row["seed"] == 17
            and (all_flagged or row["item_id"] == "synthetic/1")
        ):
            row["gold_surface_match"] = True
            record.write_text(json.dumps(row))
    summarize(output, True)
    groups = json.loads((output / "summary.json").read_text())["groups"]
    for group in (g for g in groups if g["condition"] == condition):
        assert group["accuracy"] == 0.5
        assert group["n_questions_evaluated"] == 2
        assert group["paired_vs_solo_off"]["n_questions"] == 2
        assert group["paired_vs_solo_off"]["mean"] == 0.0
        filtered = group["paired_excluding_gold_surface_match_vs_solo_off"]
        if all_flagged:
            assert group["accuracy_excluding_gold_surface_match"] is None
            assert filtered is None
            assert group["n_records_excluding_gold_surface_match"] == 0
        else:
            assert group["accuracy_excluding_gold_surface_match"] == 0.0
            assert filtered["n_questions"] == 1
            assert filtered["baseline_accuracy"] == filtered["current_accuracy"] == 0.0
            assert group["n_records_excluding_gold_surface_match"] == 2


@pytest.mark.parametrize("value", [True, False])
@pytest.mark.parametrize(
    "path",
    [
        ("seeds", 0),
        ("provider_max_new_tokens",),
        ("receiver_max_new_tokens",),
        ("online_provider_budgets", 0),
        ("ratios", 0),
        ("self_ratios", 0),
        *[
            ("sampling", mode, key)
            for mode in ("on", "off")
            for key in ("temperature", "top_p", "presence_penalty", "top_k")
        ],
    ],
)
def test_every_numeric_config_field_rejects_json_booleans(path, value):
    config = json.loads(CONFIG.read_text())
    target = config
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value
    with pytest.raises(ValueError):
        validate_config(config)
