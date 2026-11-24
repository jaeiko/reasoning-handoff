import json
from pathlib import Path

import pytest

from handoff import aime_core_handoff as core
from handoff.backend import MockBackend, MockTokenizer, generated_text_reached
from handoff.controlled import Journal, STOP_INSTRUCTION, audit, prepare, run, validate
from handoff.core import atomic_json, digest, read_json
from handoff.stage_queue import scheduled
from handoff.stage_study import report, stage_method


ITEM = {
    "id": "aime2025/test/0", "dataset": "aime2025", "kind": "integer",
    "question": "Find the total for two groups of sizes 9 and 4.", "answer": "13",
    "stage_schema": {"mode": "math", "view": "The first group has [size] members."},
}
HINT = (
    "The groups are disjoint. The two group sizes are 9 and 4. "
    "Add the sizes to compute the requested total."
)


def test_live_checkpoint_can_follow_more_than_2048_generated_tokens():
    tok = MockTokenizer()
    prefix = ("Consider the disjoint cases and derive their contributions.\n" * 55) + HINT
    draft_mention = f"The marker will be {core.MARKER} once I finish."
    assert core.stop_offset(draft_mention) is None
    stream = prefix + "\n" + core.MARKER + "\nUnsent result"
    ids = tok.encode(stream)
    end = len(tok.encode(prefix + "\n" + core.MARKER))
    assert end > 2048
    assert not generated_text_reached(tok, ids[:2048], core.MARKER)
    assert not generated_text_reached(tok, ids[:end - 1], core.MARKER)
    assert generated_text_reached(tok, ids[:end], core.MARKER)
    assert core.packet(tok.decode(ids[:end]), "core_handoff", ITEM, True) == (
        prefix, "accepted_pre_answer_checkpoint"
    )


@pytest.mark.parametrize(("draft", "reason"), [
    ("The answer is 8.\n", "answer_cue_before_checkpoint"),
    ("The final answer is thirteen.\n", "answer_cue_before_checkpoint"),
    ("The result is \\boxed{13}.\n", "answer_cue_before_checkpoint"),
    ("The two case counts therefore sum to 13.\n", "gold_number_in_candidate"),
    ("Their sum is 013.\n", "gold_number_in_candidate"),
])
def test_answer_cues_and_standalone_gold_cannot_reach_receiver(draft, reason):
    text = HINT + "\n" + draft + core.MARKER
    assert core.packet(text, "core_handoff", ITEM, True) == ("", reason)
    if reason == "answer_cue_before_checkpoint":
        assert core.stop_offset(text) < text.index(core.MARKER)


@pytest.mark.parametrize("provider", ["qwen3_4b", "qwen3_8b"])
def test_context_only_aime_runner_reconstructs_both_model_directions(tmp_path, monkeypatch, provider):
    original = MockBackend.generate
    original_template = MockTokenizer.apply_chat_template

    def native_qwen_template(self, *args, **kwargs):
        rendered = original_template(self, *args, **kwargs)
        if kwargs.get("enable_thinking"):
            return rendered.removesuffix("<think>\n")
        return rendered

    def generate(self, prompt, max_new_tokens, *args, **kwargs):
        result = original(self, prompt, max_new_tokens, *args, **kwargs)
        if kwargs.get("stop_text") == core.MARKER:
            raw = self.spec.opening + "\n" + HINT + "\n" + core.MARKER
            ids = self.tokenizer.encode(raw)
            result.update(ids=ids, raw_text=raw, text=raw, output_tokens=len(ids),
                          finish_reason="text_stop")
        return result

    monkeypatch.setattr(MockTokenizer, "apply_chat_template", native_qwen_template)
    monkeypatch.setattr(MockBackend, "generate", generate)
    src = Path(__file__).resolve().parents[1] / "configs" / "pilot_mmlupro_evidence.json"
    cfg = read_json(src)
    del cfg["evidence_pilot"]
    cfg.update(stage_pilot=True, stage_protocol=core.PROTOCOL, stage_provider=provider,
               online_datasets=["aime2025"], online_budgets=[],
               online_short_source_budget=None, full_thinking_tokens=None)
    for key, value in (("online_budgets", [2048]), ("online_short_source_budget", 2048),
                       ("full_thinking_tokens", 2048)):
        with pytest.raises(ValueError, match="context capacity"):
            validate({**cfg, key: value})
    assert scheduled(core.PROTOCOL) == (("aime2025", core.CONTEXT),)
    assert core.donor_prompt(ITEM) == core.donor_prompt({**ITEM, "answer": "999"})
    assert ITEM["question"] in core.donor_prompt(ITEM) and "[size]" not in core.donor_prompt(ITEM)
    atomic_json(tmp_path / "config.json", cfg)
    (tmp_path / "aime2025.jsonl").write_text(json.dumps(ITEM) + "\n")
    atomic_json(tmp_path / "aime2025.jsonl.meta.json", {"content_sha256": digest([ITEM])})
    path = tmp_path / "run"
    plan = prepare(tmp_path, tmp_path / "config.json", path, datasets=["aime2025"],
                   counts={"aime2025": 1}, purpose="canary")
    assert [stage_method(c) for c in plan["cases"]] == ["core_handoff", "no_hint", "solo_full"]
    run(path, "mock")
    check = audit(path)
    receiver, = set(cfg["models"]) - {provider}
    assert check["integrity_ok"] and check["complete"]
    assert check["stop_instruction_verified_requests_by_receiver"] == {receiver: 2}
    journal = Journal(path, plan, "mock")
    handoff, direct, solo = (journal.get(c) for c in plan["cases"])
    donor, answer = handoff["stages"]
    assert [donor["model"], answer["model"]] == [provider, receiver]
    assert donor["prompt"].endswith("<|im_start|>assistant\n")
    assert donor["budget"] == donor["context_limit"] - donor["input_tokens"] > 2048
    assert handoff["donor_thought"]["requested_budget"] == core.CONTEXT
    assert handoff["transferred_text"] == HINT
    assert answer["prompt"].endswith(HINT + "\n\n" + STOP_INSTRUCTION + "\n</think>\n\n")
    assert answer["thinking_budget"] is None
    assert direct["stages"][0]["thinking_budget"] is None and not direct.get("transferred_text")
    assert solo["stages"][0]["thinking_budget"] > 2048
    summary, _ = report(path)
    assert summary["all_fully_paired"]["core_handoff"]["delivered_hints"] == 1
