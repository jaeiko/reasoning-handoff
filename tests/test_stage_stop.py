import json
from pathlib import Path

import pytest

from handoff.backend import MockBackend
from handoff.controlled import Journal, STOP_INSTRUCTION, audit, prepare, run
from handoff.core import atomic_json, digest, read_json
from handoff.stage_stop import donor_prompt, formula_valid, packet
from handoff.stage_study import report


VARS = ["aperture", "pupil"]
PLAN = "Compare the areas associated with the aperture and pupil."
REL = "result = (aperture / pupil)**2"
STREAM = PLAN + "</plan><relation>" + REL + "</relation>"
ITEM = {"id": "mmlupro/validation/10", "kind": "choice", "dataset": "mmlupro",
        "question": "The pupil is 5 mm and the aperture is 50 cm. Find the ratio.\n(A) 500\n(B) 10000",
        "answer": "B", "stage_schema": {"variables": VARS, "hidden_value": "50"}}


def test_mask_and_first_relation_are_gold_independent():
    q = donor_prompt(ITEM)
    assert "[aperture] cm" in q and "50" not in q and "(A)" not in q
    assert donor_prompt({**ITEM, "answer": "A"}) == q
    assert packet(PLAN + "</plan>", "plan", VARS, True) == (PLAN, "accepted")
    assert packet(STREAM, "relation", VARS, True) == (PLAN + "\n" + REL, "accepted")
    assert packet(STREAM, "fixed", VARS, False)[0] == PLAN + "\n" + REL
    for expr in ("50 = 500", "result = aperture /", "result = aperture / 5",
                 "result = aperture.__class__(pupil)", "result = aperture*pupil+sin"):
        assert not formula_valid(expr, VARS)
    assert not packet("I have an idea.</plan>", "plan", VARS, True)[0]
    assert not packet("Compare pupil and aperture: 10000.</plan>", "plan", VARS, True)[0]
    assert not packet(STREAM + "Answer B", "relation", VARS, True)[0]
    assert not packet(PLAN, "plan", VARS, False)[0]


@pytest.mark.parametrize("produce_markers", [True, False])
def test_five_matched_conditions_and_scored_fallback(tmp_path, monkeypatch, produce_markers):
    gen = MockBackend.generate
    def generate(self, prompt, max_new_tokens, *args, **kwargs):
        out = gen(self, prompt, max_new_tokens, *args, **kwargs)
        if kwargs.get("stop_think") and prompt.endswith("<plan>\n"):
            stop = kwargs.get("stop_text")
            full = STREAM if produce_markers else PLAN
            stream = full[:full.index(stop)+len(stop)] if stop and stop in full else full + "</think>"
            ids = self.tokenizer.encode(stream)
            out.update(ids=ids, raw_text=stream, text=stream, output_tokens=len(ids),
                       finish_reason="text_stop" if stop and stop in full else "think_closed")
        return out
    monkeypatch.setattr(MockBackend, "generate", generate)
    root = Path(__file__).resolve().parents[1]
    config = read_json(root / "configs/pilot_mmlupro_evidence.json")
    del config["evidence_pilot"]
    config["stage_pilot"] = True
    inputs = tmp_path / "in"
    inputs.mkdir()
    (inputs / "mmlupro.jsonl").write_text(json.dumps(ITEM) + "\n")
    atomic_json(inputs / "mmlupro.jsonl.meta.json", {"content_sha256": digest([ITEM])})
    atomic_json(tmp_path / "c.json", config)
    dest = tmp_path / "results"
    plan = prepare(inputs, tmp_path / "c.json", dest, datasets=["mmlupro"],
                   counts={"mmlupro": 1}, purpose="canary")
    run(dest, "mock")
    assert audit(dest)["stop_instruction_verified_requests_by_receiver"] == {"qwen3_8b": 4}
    j = Journal(dest, plan, "mock")
    rows = {c.get("stage_cut", "solo"): j.get(c) for c in plan["cases"]}
    assert rows["relation"]["used_no_hint_fallback"] != produce_markers
    assert rows["plan"]["stages"][0]["prompt"] == rows["fixed"]["stages"][0]["prompt"]
    assert rows["relation"]["stages"][1]["prompt"].endswith(STOP_INSTRUCTION + "\n</think>\n\n")
    assert rows["relation"]["cost"]["input_tokens"] == sum(
        s["generation"]["input_tokens"] for s in rows["relation"]["stages"])
    result, labels = report(dest)
    assert result["fully_paired_item_seeds"] == 1 and result["leakage_review"] == "pending"
    for label in labels["labels"].values():
        label.update(decision="exposed", reason="fixture")
    atomic_json(tmp_path / "review.json", labels)
    assert report(dest, tmp_path / "review.json")[0]["exclude_exposed"]["solo_capped"] is None
