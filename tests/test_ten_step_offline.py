"""Offline ten-step handoff (experiments/ten_step_offline)."""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments/ten_step_offline"))

import steps  # noqa: E402
import study  # noqa: E402
from handoff.backend import MockBackend, MockTokenizer  # noqa: E402
from handoff.core import MODELS, read_json  # noqa: E402

DATA = ROOT / "tests/fixtures/synthetic.jsonl"
CONFIG = ROOT / "experiments/ten_step_offline/config_qwen3_4b_8b.json"


def step_trace(count, *, bad_at=None):
    parts = []
    for n in range(1, count + 1):
        shown = n + 1 if n == bad_at else n
        parts.append(f"Step {shown}: compare clue {n} with the options.\n[END STEP {shown}]\n")
    return "".join(parts) + "So the option follows."


class StepModel(MockBackend):
    """Mock that writes numbered steps when the prompt asks for them."""

    plan = {}  # model key -> trace text for solo_steps ("" = empty thinking)

    def generate(self, prompt, max_new_tokens, seed, sampling, **options):
        if steps.STEP_REQUEST not in prompt:
            return super().generate(prompt, max_new_tokens, seed, sampling, **options)
        trace = self.plan.get(self.spec.key, step_trace(10))
        label = options["answer_domain"]["labels"][0]
        # The mock chat template already opens thinking; real Qwen3 generates the tag.
        opening = "" if prompt.rstrip().endswith("<think>") else "<think>\n"
        text = opening + trace + "\n</think>\n\n<answer>" + label + "</answer>"
        ids = self.tokenizer.encode(text)[:max_new_tokens]
        raw = self.tokenizer.decode(ids)
        return {"ids": ids, "raw_text": raw, "text": raw, "input_tokens": len(prompt),
                "output_tokens": len(ids),
                "finish_reason": "length" if len(ids) >= max_new_tokens else "answer_closed",
                "generation_seconds": None}


@pytest.fixture
def scripted(monkeypatch):
    def load(store, key, warmup=True):
        return StepModel(MODELS[key])
    monkeypatch.setattr(study, "initialize_model", load)
    StepModel.plan = {}
    return StepModel


def _config(tmp_path, **changes):
    config = {**read_json(CONFIG), **changes}
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config), encoding="utf-8")
    return path


def _rows(out):
    return {tuple(r["key"]): r for r in (read_json(p) for p in (out / "records").glob("*.json"))}


def test_step_request_is_the_school_instruction():
    assert steps.STEP_REQUEST.startswith("\n\nInside your reasoning, solve this problem in exactly ten")
    assert "'[END STEP N]'" in steps.STEP_REQUEST


def test_step_cuts_end_exactly_at_each_marker():
    tok = MockTokenizer()
    ids = tok.encode(step_trace(10))
    cuts, errors = steps.step_cuts(ids, tok)
    assert sorted(cuts) == list(range(1, 11)) and errors == []
    for n, cut in cuts.items():
        assert cut["text"].endswith(f"[END STEP {n}]") and steps.ends_at_step(cut["text"], n)
        assert tok.decode(ids[: cut["token_count"]]) == cut["text"]


def test_out_of_order_marker_stops_later_steps():
    tok = MockTokenizer()
    cuts, errors = steps.step_cuts(tok.encode(step_trace(6, bad_at=4)), tok)
    assert sorted(cuts) == [1, 2, 3] and errors
    assert steps.missing_reason("complete", errors) == "malformed_or_out_of_order_step_marker"


def test_missing_reasons():
    assert steps.missing_reason("empty", []) == "source_trace_empty"
    assert steps.missing_reason("partial", []) == "model_context_limit_before_step"
    assert steps.missing_reason("complete", []) == "donor_closed_before_requested_step"
    assert steps.missing_reason("missing_open", []) == "source_trace_invalid"


def test_full_run_counts_prompts_and_audit(tmp_path, scripted):
    out = tmp_path / "run"
    study.run(_config(tmp_path), DATA, out, "mock", "all")
    rows = _rows(out)
    items, models = 2, 2
    solo = items * models * 3
    receivers = items * models * (10 + 1)  # per receiver: 10 cross steps + 1 self step
    assert len(rows) == solo + 2 * receivers
    donor = rows[("solo_steps", "synthetic/1", "qwen3_4b", 17)]
    assert donor["steps_completed"] == 10 and steps.STEP_REQUEST in donor["prompt"]
    assert steps.STEP_REQUEST not in rows[("solo_on", "synthetic/1", "qwen3_4b", 17)]["prompt"]
    force = rows[("handoff", "synthetic/1", "qwen3_4b", "qwen3_8b", 17, 3)]
    assert force["prefix"]["text"].endswith("[END STEP 3]")
    assert force["prompt"].endswith("<think>\n" + force["prefix"]["text"] + "\n</think>\n\n")
    assert steps.STEP_REQUEST not in force["prompt"]
    free = rows[("handoff_fg", "synthetic/1", "qwen3_4b", "qwen3_8b", 17, 3)]
    assert free["prompt"].endswith("<think>\n" + free["prefix"]["text"])
    assert free["prefix"] == force["prefix"] and free["receiver_thinking"] is True
    assert ("self", "synthetic/1", "qwen3_8b", "qwen3_8b", 17, 5) in rows
    report = study.audit(out)
    assert report["integrity_ok"] and report["complete"], report["errors"]
    summary = study.summarize(out)
    assert summary["donor_steps_completed"] == {"qwen3_4b": {10: 2}, "qwen3_8b": {10: 2}}
    assert summary["fg_vs_force_paired"]


def test_short_and_empty_donors_are_recorded_not_fatal(tmp_path, scripted):
    scripted.plan = {"qwen3_8b": "", "qwen3_4b": step_trace(7)}
    out = tmp_path / "run"
    study.run(_config(tmp_path), DATA, out, "mock", "all")
    rows = _rows(out)
    empty = rows[("solo_steps", "synthetic/1", "qwen3_8b", 17)]
    assert empty["steps_completed"] == 0 and empty["missing_step_reason"] == "source_trace_empty"
    lost = rows[("handoff", "synthetic/1", "qwen3_8b", "qwen3_4b", 17, 1)]
    assert lost["status"] == "step_unavailable" and lost["evaluation"]["correct"] is False
    assert rows[("handoff_fg", "synthetic/1", "qwen3_8b", "qwen3_4b", 17, 1)]["status"] == "step_unavailable"
    assert rows[("handoff", "synthetic/1", "qwen3_4b", "qwen3_8b", 17, 7)]["status"] == "completed"
    late = rows[("handoff", "synthetic/1", "qwen3_4b", "qwen3_8b", 17, 8)]
    assert late["status"] == "step_unavailable" and late["reason"] == "donor_closed_before_requested_step"
    assert study.audit(out)["integrity_ok"]


def test_resume_skips_saved_records_and_audit_catches_edits(tmp_path, scripted):
    out = tmp_path / "run"
    config = _config(tmp_path)
    study.run(config, DATA, out, "mock", "solo")
    with pytest.raises(ValueError, match="solo_steps"):
        study.run_receivers(study.open_store(read_json(config), DATA, tmp_path / "other", "mock"))
    study.run(config, DATA, out, "mock", "receive")
    before = {p.name: p.stat().st_mtime_ns for p in (out / "records").glob("*.json")}
    study.run(config, DATA, out, "mock", "receive")
    assert before == {p.name: p.stat().st_mtime_ns for p in (out / "records").glob("*.json")}
    path = next(p for p in (out / "records").glob("*.json")
                if read_json(p)["condition"] == "handoff" and read_json(p)["status"] == "completed")
    row = read_json(path)
    row["prefix"]["text"] += " extra"
    path.write_text(json.dumps(row), encoding="utf-8")
    assert {e["issue"] for e in study.audit(out)["errors"]} == {"prefix"}


def test_config_rejects_bad_steps_and_mock_on_real_data(tmp_path):
    config = read_json(CONFIG)
    for bad in ({"steps": [0, 1]}, {"self_steps": [5, 5]}, {"solo_conditions": ["solo_on"]},
                {"answer_policy": "free"}):
        with pytest.raises(ValueError):
            study.validate_config({**config, **bad})
    real = tmp_path / "real.jsonl"
    real.write_text(json.dumps({"id": "logiqa/dev/1", "dataset": "logiqa", "question": "Q\n(A) x\n(B) y",
                                "answer": "A", "kind": "choice"}) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="합성"):
        study.open_store(config, real, tmp_path / "out", "mock")
