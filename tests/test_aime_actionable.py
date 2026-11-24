import json
from pathlib import Path

import pytest

from handoff import aime_actionable as hints
from handoff.backend import MockBackend, MockTokenizer, generated_text_reached
from handoff.controlled import Journal, STOP_INSTRUCTION, audit, prepare, run, validate
from handoff.core import atomic_json, digest, read_json
from handoff.stage_queue import qualify, scheduled
from handoff.stage_study import report


ITEM = {"id": "aime2025/test/fixture", "dataset": "aime2025", "kind": "integer",
        "question": "Assign flavors to nine players.", "answer": "16",
        "stage_schema": {"mode": "math", "view": "Assign flavors to [team_size] players."}}
REL = "c + v + s = team_size</relation>"
STEP = "<next>Sum the player assignments over possible counts of c and v.</next>"
TARGET = "target = comb(team_size, c) * comb(team_size-c, v)</relation>"


@pytest.mark.parametrize(("stream", "accepted", "reason"), [
    (REL + STEP, REL.removesuffix(hints.FIRST) + "\n" + STEP[6:-7], "operation_after_relation"),
    (TARGET + STEP, TARGET.removesuffix(hints.FIRST) + "\n" + STEP[6:-7], "operation_after_relation"),
])
def test_stops_at_first_verified_token_and_transfers_exact_packet(stream, accepted, reason):
    tok = MockTokenizer()
    ids = tok.encode(stream + "never send")
    end = next(i for i in range(1, len(ids) + 1) if generated_text_reached(tok, ids[:i], hints.READY))
    actual = tok.decode(ids[:end])
    assert actual == stream
    assert hints.packet(actual, "ready", ITEM, True) == (accepted, reason)
    assert hints.packet(actual, "ready", {**ITEM, "answer": "850"}, True) == (accepted, reason)


@pytest.mark.parametrize("stream", [
    REL, REL + "<next>Just solve the equation for c.</next>",
    REL + "<next>Sum unrelated apples and oranges.</next>",
    REL + "<next>Sum the player assignments for c to get the answer is 16.</next>",
    TARGET, "target = 16</relation>", "target = 8*2</relation>", "target = solve(x)</relation>",
    "target = target + c</relation>", "target = 1e999*x</relation>",
    "target = x.__class__(y)</relation>", "target = x/y", "c + v = team_size</relation><answer>16</answer>",
])
def test_missing_next_unguarded_answer_or_tautology_cannot_trigger_ready(stream):
    assert not hints.stop_seen(stream, hints.READY)
    assert not hints.packet(stream, "ready", ITEM, False)[0]


def test_fixed_and_first_conditions_do_not_expose_declared_answers():
    assert hints.packet(REL, "relation", ITEM, True)[0] == "c + v + s = team_size"
    assert hints.packet("x = (x + 1) / 2</relation>", "relation", ITEM, True)[0]
    assert hints.packet(REL + STEP + " The final answer is 16", "fixed", ITEM, False)[0] == ""
    assert hints.packet("target = 16</relation>", "fixed", ITEM, False)[0] == ""
    assert hints.packet("target = 8*2</relation>", "fixed", ITEM, False)[0] == ""
    assert hints.packet("16", "fixed", ITEM, False)[0] == ""
    assert hints.packet(REL + "<nex", "fixed", ITEM, False)[0] == "c + v + s = team_size"
    assert hints.donor_prompt(ITEM) == hints.donor_prompt({**ITEM, "question": "hidden full input", "answer": "991"})
    assert "nine" not in hints.donor_prompt(ITEM) and "[team_size]" in hints.donor_prompt(ITEM)


@pytest.mark.parametrize("give_next", [True, False])
@pytest.mark.parametrize(("provider", "receiver"), [(None, "qwen3_8b"), ("qwen3_8b", "qwen3_4b")])
def test_normal_runner_audits_all_five_conditions_and_costs_failed_hints(
        tmp_path, monkeypatch, give_next, provider, receiver):
    original = MockBackend.generate

    def generate(self, prompt, max_new_tokens, *args, **kwargs):
        result = original(self, prompt, max_new_tokens, *args, **kwargs)
        if kwargs.get("stop_think") and prompt.endswith(hints.OPEN + "\n"):
            ids = self.tokenizer.encode(REL + (STEP if give_next else "") + "</think>")
            stop = kwargs.get("stop_text")
            end = next((i for i in range(1, len(ids) + 1)
                        if generated_text_reached(self.tokenizer, ids[:i], stop)), None)
            ids = ids[:end]
            raw = self.tokenizer.decode(ids)
            result.update(ids=ids, raw_text=raw, text=raw, output_tokens=len(ids),
                          finish_reason="text_stop" if end is not None else "think_closed")
        return result

    monkeypatch.setattr(MockBackend, "generate", generate)
    root = Path(__file__).resolve().parents[1]
    cfg = read_json(root / "configs/pilot_mmlupro_evidence.json")
    del cfg["evidence_pilot"]
    cfg.update(stage_pilot=True, stage_protocol=hints.PROTOCOL, online_datasets=["aime2025"])
    if provider:
        cfg["stage_provider"] = provider
    with pytest.raises(ValueError):
        validate({**cfg, "online_datasets": ["musr"]})
    with pytest.raises(ValueError):
        validate({**cfg, "stage_provider": "qwen3_0_6b"})
    assert scheduled(hints.PROTOCOL) == (("aime2025", 2048),)
    atomic_json(tmp_path / "config.json", cfg)
    (tmp_path / "aime2025.jsonl").write_text(json.dumps(ITEM) + "\n")
    atomic_json(tmp_path / "aime2025.jsonl.meta.json", {"content_sha256": digest([ITEM])})
    path = tmp_path / "run"
    plan = prepare(tmp_path, tmp_path / "config.json", path, datasets=["aime2025"],
                   counts={"aime2025": 1}, purpose="canary")
    expected_provider = provider or "qwen3_4b"
    assert {c["receiver"] for c in plan["cases"]} == {receiver}
    assert {c["provider"] for c in plan["cases"]} == {None, expected_provider}
    run(path, "mock")
    check = audit(path)
    assert check["integrity_ok"] and check["complete"]
    assert check["stop_instruction_verified_requests_by_receiver"] == {receiver: 4}
    assert qualify(path, 5)["cue_checked"] == 4
    journal = Journal(path, plan, "mock")
    rows = {c.get("stage_cut", "solo_capped"): journal.get(c) for c in plan["cases"]}
    assert set(rows) == {"fixed", "relation", "ready", "no_hint", "solo_capped"}
    r = rows["ready"]
    assert r["used_no_hint_fallback"] is not give_next
    assert len(r["stages"]) == 2 and r["cost"]["output_tokens"] == sum(s["generation"]["output_tokens"] for s in r["stages"])
    assert [s["model"] for s in r["stages"]] == [expected_provider, receiver]
    assert r["stages"][0]["prompt"] == rows["relation"]["stages"][0]["prompt"]
    assert r["stages"][0]["seed"] == rows["fixed"]["stages"][0]["seed"]
    assert r["stages"][1]["prompt"].endswith(STOP_INSTRUCTION + "\n</think>\n\n")
    metrics, _ = report(path)
    assert metrics["fully_paired_item_seeds"] == 1 and set(metrics["all_fully_paired"]) == set(rows)
