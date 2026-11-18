import hashlib
import json
from dataclasses import asdict

import pytest

from handoff.backend import MockTokenizer
from handoff.core import MODELS, make_prompt, question_prompt
from handoff.prompt_probe import (
    BAN, VARIANTS, classify, gpu_guard, inspect_case, prepare, summarize_probe,
    variant_question, verify_sources,
)


class Tokenizer(MockTokenizer):
    def __len__(self):
        return 256


def case(empty=True):
    tokenizer = Tokenizer()
    item = {"id": "mmlupro/validation/30", "dataset": "mmlupro", "kind": "choice",
            "question": "Which?\n(A) alpha\n(B) beta", "answer": "B"}
    prompt = make_prompt(tokenizer, MODELS["qwen3_8b"], question_prompt(item, 2), True)
    raw = ("\n" if empty else "Compare both choices.") + "</think><answer>A</answer>"
    row = {"key": ["solo_on", item["id"], "qwen3_8b", 17], "condition": "solo_on",
           "receiver": "qwen3_8b", "seed": 17, "item_id": item["id"],
           "fingerprint": "source", "prompt": prompt,
           "trace": {"status": "empty" if empty else "complete"},
           "generation": {"ids": tokenizer.encode(raw), "raw_text": raw,
                          "input_tokens": len(tokenizer.encode(prompt)),
                          "output_tokens": len(tokenizer.encode(raw))}}
    original = json.dumps(row, ensure_ascii=False, indent=2).encode() + b"\n"
    manifest = {"synthetic": False, "models": {"qwen3_8b": asdict(MODELS["qwen3_8b"])},
                "fingerprint": "source", "config": {"dtype": "bfloat16",
                "sampling": {"on": {"temperature": 0.6}}},
                "runtime": {"packages": {"torch": "2.11.0", "transformers": "5.20.2"}}}
    return {"record": row, "item": item, "source_manifest": manifest,
            "cohort": "observed_empty" if empty else "nonempty_control",
            "source_sha256": hashlib.sha256(original).hexdigest()}


def test_variants_edit_only_instructions_and_do_not_read_gold():
    item = case()["item"]
    item["question"] += "\nQuoted task text: " + BAN
    other = {**item, "answer": "SECRET", "solution": "HIDDEN"}
    for variant in VARIANTS:
        text = variant_question(item, variant)
        assert text.startswith(item["question"])
        assert text == variant_question(other, variant)
        assert "SECRET" not in text and "HIDDEN" not in text
    assert variant_question(item, "legacy_v2") == question_prompt(item, 2)
    assert variant_question(item, "remove_reasoning_ban").count(BAN) == 1
    assert variant_question(item, "explicit_think").endswith("\n/think")
    aime = {"kind": "integer", "dataset": "aime2025", "question": "Compute."}
    assert "or a derivation" not in variant_question(aime, "remove_reasoning_ban")


def test_real_path_inspection_distinguishes_empty_from_started_trace():
    pytest.importorskip("torch")
    for empty in [True, False]:
        result = inspect_case(case(empty), Tokenizer())
        assert result["observed"] == ("empty_closed" if empty else "nonempty_closed")
        assert result["preclose_scores_unchanged_steps"] > 0
    c = case()
    c["record"]["generation"]["raw_text"] += "changed"
    with pytest.raises(ValueError, match="보존"):
        inspect_case(c, Tokenizer())


def test_short_probe_does_not_count_truncated_thinking_as_empty():
    tok = Tokenizer()
    spec = MODELS["qwen3_8b"]
    prompt = make_prompt(tok, spec, "Task", True)
    assert classify(tok.encode("I need to compare"), tok, spec, prompt) == "nonempty_started"
    assert classify(tok.encode("\n\n"), tok, spec, prompt) == "undecided_whitespace"
    prompt_without_open = "user task assistant"
    assert classify(tok.encode("<answer>A</answer>"), tok, spec,
                    prompt_without_open) == "structural_missing_open"


@pytest.mark.parametrize("prefix", ["A source sentence.", ""])
def test_unimplemented_on_handoff_cannot_silently_drop_prefix(prefix):
    with pytest.raises(ValueError, match="전달문을 무시"):
        make_prompt(Tokenizer(), MODELS["qwen3_8b"], "Task", True, prefix)
    off = make_prompt(Tokenizer(), MODELS["qwen3_8b"], "Task", False, "A source sentence.")
    assert "A source sentence." in off


def test_prepare_is_frozen_and_never_writes_to_source(tmp_path):
    pytest.importorskip("torch")
    cases = tmp_path / "cases.json"
    cases.write_text(json.dumps([case()]))
    source = tmp_path / "original"
    source.mkdir()
    marker = source / "record.json"
    marker.write_text("preserved")
    protection = tmp_path / "protection.json"
    proof = {"protected_suite": str(source), "protected_gpu_uuids": ["GPU-original"],
             "source_files_sha256": {str(marker): hashlib.sha256(marker.read_bytes()).hexdigest()}}
    protection.write_text(json.dumps(proof))
    original = marker.read_bytes()
    with pytest.raises(ValueError, match="기존 실험"):
        prepare(cases, protection, source / "child", [17], tokenizer=Tokenizer())
    output = tmp_path / "diagnostic"
    result = prepare(cases, protection, output, [17, 18], tokenizer=Tokenizer())
    assert result["planned_probes"] == 6
    plan = json.loads((output / "plan.json").read_text())
    assert plan["diagnostic_only"] and len(plan["prompts"][0]) == 3
    assert marker.read_bytes() == original
    verify_sources(plan)
    with pytest.raises(FileExistsError):
        prepare(cases, protection, output, [17], tokenizer=Tokenizer())
    marker.write_text("changed")
    with pytest.raises(ValueError, match="보존"):
        verify_sources(plan)


def test_gpu_guard_rejects_protected_busy_and_ambiguous_devices(monkeypatch):
    responses = iter(["GPU-original, RTX A5000\n"])
    monkeypatch.setattr("handoff.prompt_probe.subprocess.check_output", lambda *a, **k: next(responses))
    with pytest.raises(ValueError, match="ZebraLogic"):
        gpu_guard(["GPU-original"])
    responses = iter(["GPU-new, RTX A5000\n", "GPU-new, 123\n"])
    with pytest.raises(ValueError, match="이미 다른"):
        gpu_guard(["GPU-original"])
    responses = iter(["GPU-new, RTX A5000\nGPU-other, RTX A5000\n"])
    with pytest.raises(ValueError, match="한 대"):
        gpu_guard(["GPU-original"])
    responses = iter(["GPU-new, RTX A5000\n", ""])
    assert gpu_guard(["GPU-original"])["protected_gpu_is_different"]


def test_partial_summary_reports_missing_probes_without_accuracy(tmp_path):
    (tmp_path / "records").mkdir()
    plan = {"cases": [case()], "seeds": [17, 18], "fingerprint": "frozen",
            "schedule": [[0, seed, v] for seed in [17, 18] for v in VARIANTS]}
    (tmp_path / "plan.json").write_text(json.dumps(plan))
    row = {"case_index": 0, "item_id": case()["item"]["id"], "variant": "legacy_v2",
           "observed": "empty_closed", "reproduced": True, "seed": 17, "fingerprint": "frozen"}
    (tmp_path / "records/one.json").write_text(json.dumps(row))
    result = summarize_probe(tmp_path)
    assert result["saved"] == 1 and not result["complete"]
    assert result["groups"][0]["outcomes"] == {"empty_closed": 1}
    assert result["groups"][1]["saved"] == 0
    assert "accuracy" not in json.dumps(result)
    (tmp_path / "records/duplicate.json").write_text(json.dumps(row))
    with pytest.raises(ValueError, match="중복"):
        summarize_probe(tmp_path)
