"""Offline receiver free generation: the saved donor cut opens the receiver's thinking."""
import json
from pathlib import Path

import pytest

from handoff.audit import audit_run
from handoff.backend import MockTokenizer
from handoff.core import MODELS, atomic_json, digest, make_free_generation_prompt, parse_continuation
from handoff.judgment import conditional_accuracy, export_candidates
from handoff.plan import planned_cases
from handoff.report import summarize
from handoff import runner
from handoff.runner import run, validate_config

ROOT = Path(__file__).parents[1]
DATA = ROOT / "tests/fixtures/synthetic.jsonl"
FG_CONFIG = ROOT / "configs/pilot_qwen3_4b_8b_v2_fg.json"


def _config(tmp_path, **changes):
    config = json.loads((ROOT / "configs/pilot_qwen3_4b_8b_v2.json").read_text(encoding="utf-8"))
    config.update({"receiver_free_generation": True, **changes})
    path = tmp_path / "fg.json"
    path.write_text(json.dumps(config), encoding="utf-8")
    return path


def _rows(directory):
    return {tuple(r["key"]): r for r in (
        json.loads(p.read_text(encoding="utf-8")) for p in (directory / "records").glob("*.json"))}


def test_vast_fg_config_only_adds_the_flag():
    base = json.loads((ROOT / "configs/pilot_qwen3_4b_8b_v2.json").read_text(encoding="utf-8"))
    fg = json.loads(FG_CONFIG.read_text(encoding="utf-8"))
    assert fg.pop("receiver_free_generation") is True
    assert fg == base


def test_plan_pairs_every_offline_transfer_with_free_generation(tmp_path):
    config = json.loads(_config(tmp_path).read_text(encoding="utf-8"))
    items = [json.loads(line) for line in DATA.read_text(encoding="utf-8").splitlines()]
    cases = planned_cases(config, items).values()
    closed = {tuple(c["key"][1:]) for c in cases if c["condition"] in ("handoff", "self")}
    free = {tuple(c["key"][1:]) for c in cases if c["condition"] in ("handoff_fg", "self_fg")}
    assert closed == free and len(free) == len(items) * 10  # 2 receivers x (4 cross + 1 self)
    config["receiver_free_generation"] = False
    assert not any(c["condition"].endswith("_fg") for c in planned_cases(config, items).values())


def test_free_generation_reuses_the_same_cut_inside_open_thinking(tmp_path):
    config, out = _config(tmp_path), tmp_path / "run"
    run(config, DATA, out, "mock", "solo")
    run(config, DATA, out, "mock", "handoff")
    assert not any(k[0].endswith("_fg") for k in _rows(out))
    run(config, DATA, out, "mock", "handoff_fg")
    rows = _rows(out)
    assert len(rows) == 2 * (4 + 10 + 10)
    free = [r for r in rows.values() if r["condition"] in ("handoff_fg", "self_fg")]
    assert len(free) == 20
    for row in free:
        paired = rows[(row["condition"][:-3], *row["key"][1:])]
        spec = MODELS[row["receiver"]]
        assert row["status"] == paired["status"] == "completed"
        assert row["prefix"] == paired["prefix"]
        assert row["source_record_digest"] == paired["source_record_digest"]
        assert row["receiver_thinking"] is True and paired["receiver_thinking"] is False
        # Open thinking block holding the prefix, nothing appended after it.
        assert row["prompt"].endswith(spec.opening + "\n" + row["prefix"]["text"])
        assert spec.closing not in row["prompt"]
        assert row["continuation"]["status"] == "complete"
        assert row["continuation"]["text"] and row["evaluation"]["answer_format_valid"]
        assert row["generation"]["answer_constraint"]["activation"] == "after_think"
        budget = row["free_generation_budget"]
        assert budget["requested_thought_tokens"] == 32768 == budget["effective_thought_tokens"]
        assert row["generation"]["bounded_thinking"]["limit"] == 32768
        assert row["continuation"]["natural_close"] is True
        assert "full_reasoning_incomplete" not in row["evaluation"]
        assert row["exposure"] == paired["exposure"]
    mtimes = {p: p.stat().st_mtime_ns for p in (out / "records").glob("*.json")}
    run(config, DATA, out, "mock", "handoff_fg")  # resume skips saved records
    assert mtimes == {p: p.stat().st_mtime_ns for p in (out / "records").glob("*.json")}
    assert audit_run(out)["ok"]
    summarize(out, True)
    groups = json.loads((out / "summary.json").read_text(encoding="utf-8"))["groups"]
    assert {"handoff_fg", "self_fg"} <= {g["condition"] for g in groups}
    for group in (g for g in groups if g["condition"] in ("handoff_fg", "self_fg")):
        assert group["fg_completed"] == 2 and group["fg_natural_close"] == 2
        assert group["paired_vs_force_answer"]["n_questions"] == 2
        assert group["paired_vs_force_answer_delivered"]["n_questions"] == 2


def test_all_stage_runs_free_generation_when_enabled(tmp_path):
    out = tmp_path / "run"
    run(_config(tmp_path), DATA, out, "mock", "all")
    assert sum(k[0].endswith("_fg") for k in _rows(out)) == 20
    assert audit_run(out)["ok"]


def test_free_generation_stage_needs_the_flag(tmp_path):
    config = _config(tmp_path, receiver_free_generation=False)
    with pytest.raises(ValueError, match="receiver_free_generation"):
        run(config, DATA, tmp_path / "run", "mock", "handoff_fg")


def test_audit_catches_edited_continuation_and_prompt(tmp_path):
    out = tmp_path / "run"
    run(_config(tmp_path), DATA, out, "mock", "all")
    row = next(r for r in _rows(out).values() if r["condition"] == "handoff_fg")
    path = out / "records" / (digest(row["key"]) + ".json")
    atomic_json(path, {**row, "continuation": {**row["continuation"], "text": "edited"}})
    assert "continuation" in {e["code"] for e in audit_run(out)["errors"]}
    atomic_json(path, {**row, "prompt": row["prompt"] + "\n</think>\n\n"})
    assert "prefix_prompt" in {e["code"] for e in audit_run(out)["errors"]}


def test_one_judgment_covers_both_receivers_of_a_prefix(tmp_path):
    out = tmp_path / "run"
    run(_config(tmp_path), DATA, out, "mock", "all")
    rows = list(_rows(out).values())
    # Make every transferred prefix a candidate so the pairing is exercised.
    for row in rows:
        if row.get("exposure"):
            row["exposure"] = {**row["exposure"], "gold_surface_match": True}
            atomic_json(out / "records" / (digest(row["key"]) + ".json"), row)
    summary = export_candidates(out)
    closed = sum(r["condition"] in ("handoff", "self") and r["status"] == "completed" for r in rows)
    assert summary["candidates"] == closed
    candidates = [json.loads(x) for x in (out / "exposure_candidates.jsonl").read_text(encoding="utf-8").splitlines()]
    judged = out / "judged.jsonl"
    judged.write_text("".join(json.dumps({**c, "judgment": "exposed"}) + "\n" for c in candidates),
                      encoding="utf-8")
    result = conditional_accuracy(out, judged)
    for group in result["groups"]:
        if group["condition"] in ("handoff_fg", "self_fg"):
            assert group["exclusion_set"] == "judged_exposed"
            assert group["pending_judgments"] == 0 and group["conditional_n"] == 0


class _QwenThinkingTemplate(MockTokenizer):
    """Qwen3's real ON template ends at the assistant header; the model opens thinking."""

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, enable_thinking=True):
        return "<|im_start|>user\n" + messages[0]["content"] + "<|im_end|>\n<|im_start|>assistant\n"


def test_prompt_opens_thinking_when_the_template_does_not():
    spec = MODELS["qwen3_8b"]
    prompt = make_free_generation_prompt(_QwenThinkingTemplate(), spec, "Q?", "First step.")
    assert prompt.endswith("<|im_start|>assistant\n<think>\nFirst step.")
    with pytest.raises(ValueError):
        make_free_generation_prompt(_QwenThinkingTemplate(), spec, "Q?", "  ")


def test_unclosed_continuation_has_no_answer():
    tokenizer, spec = MockTokenizer(), MODELS["qwen3_8b"]
    parsed = parse_continuation(tokenizer.encode("still thinking"), tokenizer, spec)
    assert parsed["status"] == "unclosed" and parsed["answer_text"] == ""
    closed = parse_continuation(tokenizer.encode("</think>\n\n<answer>B</answer>"), tokenizer, spec)
    assert closed["status"] == "complete" and closed["text"] == ""
    assert closed["answer_raw_text"] == "\n\n<answer>B</answer>"


def test_thought_cap_keeps_the_answer_but_fails_the_attempt(tmp_path, monkeypatch):
    out, config = tmp_path / "run", _config(tmp_path)
    run(config, DATA, out, "mock", "solo")
    run(config, DATA, out, "mock", "handoff")
    original = runner.free_generation_budget

    def tight(model, spec, prompt, requested):
        # A context that leaves exactly 8 thought tokens after the reservations.
        budget = original(model, spec, prompt, requested)
        limit = budget["input_tokens"] + 64 + budget["closing_tokens"] + 8
        return {**budget, "context_limit": limit, "effective_thought_tokens": 8}

    monkeypatch.setattr(runner, "free_generation_budget", tight)
    run(config, DATA, out, "mock", "handoff_fg")
    free = [r for r in _rows(out).values() if r["condition"] in ("handoff_fg", "self_fg")]
    assert len(free) == 20 and all(r["status"] == "completed" for r in free)
    for row in free:
        assert row["continuation"]["natural_close"] is False
        assert row["continuation"]["termination"] == "budget" and row["continuation"]["tokens"] == 8
        assert row["evaluation"]["correct"] is False and row["evaluation"]["full_reasoning_incomplete"]
        assert row["evaluation"]["answer_evaluation"]["answer_format_valid"]
    assert audit_run(out)["ok"]
    summarize(out, True)
    groups = json.loads((out / "summary.json").read_text(encoding="utf-8"))["groups"]
    assert all(g["fg_thought_cap_reached"] == 2 for g in groups if g["condition"].endswith("_fg"))


def test_context_shortfall_is_a_recorded_failure_not_a_stop(tmp_path, monkeypatch):
    out, config = tmp_path / "run", _config(tmp_path)
    run(config, DATA, out, "mock", "solo")
    run(config, DATA, out, "mock", "handoff")
    monkeypatch.setattr(runner, "context_limit", lambda model: 100)
    run(config, DATA, out, "mock", "handoff_fg")
    free = [r for r in _rows(out).values() if r["condition"] in ("handoff_fg", "self_fg")]
    assert len(free) == 20
    assert all(r["status"] == "invalid_source" and r["reason"] == "receiver_context_limit"
               and r["evaluation"]["correct"] is False and not r.get("generation") for r in free)
    assert audit_run(out)["ok"]


def test_free_generation_needs_qwen3_and_finite_answers(tmp_path):
    base = json.loads(FG_CONFIG.read_text(encoding="utf-8"))
    validate_config(base)
    with pytest.raises(ValueError, match="receiver_free_generation"):
        validate_config({**base, "answer_policy": "prompt"})
    other = json.loads((ROOT / "configs/pilot_qwen35_v2.json").read_text(encoding="utf-8"))
    with pytest.raises(ValueError, match="receiver_free_generation"):
        validate_config({**other, "receiver_free_generation": True})
