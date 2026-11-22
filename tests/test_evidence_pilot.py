import json
from pathlib import Path

import pytest

from handoff.backend import MockTokenizer, generated_text_reached
from handoff.controlled import IntegrityError, Journal, audit, prepare, run
from handoff.core import atomic_json, digest, read_json
from handoff.evidence import EVIDENCE_CLOSE, evidence_packet
from handoff.evidence_review import paired_summary, review_template


ROOT = Path(__file__).parents[1]


def pilot(tmp_path, cap=512):
    config = read_json(ROOT / "configs/pilot_mmlupro_evidence.json")
    config.update(online_budgets=[cap], online_short_source_budget=cap)
    config["devices"]["qwen3_8b"] = "cuda:0"
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    items = [{"id": f"mmlupro/validation/{i}", "dataset": "mmlupro", "kind": "choice",
              "question": f"Question {i}?\n(A) First\n(B) Second", "answer": "A"} for i in range(3)]
    source = inputs / "mmlupro.jsonl"
    source.write_text("".join(json.dumps(i) + "\n" for i in items))
    atomic_json(inputs / "mmlupro.jsonl.meta.json", {"content_sha256": digest(items)})
    atomic_json(tmp_path / "config.json", config)
    directory = tmp_path / "run"
    plan = prepare(inputs, tmp_path / "config.json", directory, datasets=["mmlupro"],
                   counts={"mmlupro": len(items)}, purpose="canary")
    return directory, plan


def test_extract_exact_block_and_detect_merged_suffix():
    tok = MockTokenizer()
    trace = "\nCheck the differences within each pair.\n</evidence>\n"
    packet = evidence_packet(trace, tok)
    assert packet["text"] == trace[packet["start_char"]:packet["end_char"]]
    assert packet["provider_retokenized_tokens"] == len(tok.encode(packet["text"]))
    assert evidence_packet(trace + "Answer A", tok) is None
    assert evidence_packet(" \n</evidence>", tok) is None
    assert evidence_packet("<answer>A</answer></evidence>", tok) is None
    assert evidence_packet("a" * 65 + "</evidence>", tok) is None
    assert evidence_packet("<evidence>one<evidence>two</evidence>", tok) is None
    assert generated_text_reached(tok, tok.encode("abc</evidence>"), EVIDENCE_CLOSE)
    assert not generated_text_reached(tok, tok.encode("<evidence>part"), EVIDENCE_CLOSE)


def test_handoff_has_same_donor_prompt_and_paired_exclusion(tmp_path):
    directory, plan = pilot(tmp_path)
    result = run(directory, "mock")
    assert result["integrity_ok"] and result["saved"] == 9
    ledger = Journal(directory, plan, "mock")
    by_kind = {c["kind"]: ledger.get(c) for c in plan["cases"] if c["item_id"].endswith("/0")}
    fixed, step, solo = (by_kind[k] for k in ("online", "online_evidence", "online_solo"))
    assert fixed["stages"][0]["prompt"] == step["stages"][0]["prompt"]
    assert step["stages"][0]["prompt"].endswith("<think>\n<evidence>\n")
    assert fixed["stages"][0]["seed"] == step["stages"][0]["seed"]
    assert fixed["stages"][0]["budget"] == step["stages"][0]["budget"] == solo["stages"][0]["thinking_budget"]
    assert step["donor_thought"]["termination"] == "evidence"
    assert step["stages"][1]["thinking_budget"] is None and "receiver_thought" not in step
    assert step["transferred_text"] in step["stages"][1]["prompt"]
    assert "<evidence>" not in step["stages"][1]["prompt"]
    assert step["cost"]["input_tokens"] == sum(s["generation"]["input_tokens"] for s in step["stages"])

    reviews = tmp_path / "review.jsonl"
    assert review_template(directory, reviews) == 6
    with pytest.raises(IntegrityError, match="원문을 모두 판정"):
        paired_summary(directory, reviews)
    labels = [json.loads(line) for line in reviews.read_text().splitlines()]
    for row in labels:
        decision = "clean"
        if row["item_id"].endswith("/0") and "</evidence>" in row["transferred_text"]:
            decision = "exposed"
        if row["item_id"].endswith("/1"):
            decision = "uncertain"
        row.update(decision=decision, reason="fixture review")
    reviews.write_text("".join(json.dumps(r) + "\n" for r in labels))
    paired = paired_summary(directory, reviews)
    assert len(paired["excluded_from_all_conditions"]) == 1
    assert all(g["denominator"] == 2 for g in paired["exclude_same_exposed_questions"].values())
    assert all(g["denominator"] == 1 for g in paired["also_exclude_uncertain_questions"].values())
    assert all(g["mean_wall_seconds"] is None for g in paired["all_questions"].values())

    step["evidence_packet"]["start_char"] += 1
    del step["record_digest"]
    step["record_digest"] = digest(step)
    atomic_json(directory / "records" / (digest(step["condition"]) + ".json"), step)
    assert not audit(directory)["integrity_ok"]


def test_missing_marker_charges_sender_and_stays_in_denominator(tmp_path):
    directory, plan = pilot(tmp_path, cap=22)
    result = run(directory, "mock")
    assert result["integrity_ok"] and result["complete"]
    journal = Journal(directory, plan, "mock")
    for condition in plan["cases"]:
        if condition["kind"] != "online_evidence":
            continue
        row = journal.get(condition)
        assert row["status"] == "unavailable" and "transferred_text" not in row
        assert [stage["name"] for stage in row["stages"]] == ["donor_thought"]
        assert row["cost"]["output_tokens"] == 22 and row["cost"]["metrics_complete"]
    template = tmp_path / "review.jsonl"
    review_template(directory, template)
    labels = [json.loads(line) for line in template.read_text().splitlines()]
    for entry in labels:
        entry.update(decision="clean", reason="fixture without answer")
    template.write_text("".join(json.dumps(entry) + "\n" for entry in labels))
    group = paired_summary(directory, template)["exclude_same_exposed_questions"]["evidence_stop"]
    assert group["denominator"] == 3 and group["protocol_correct"] == 0
