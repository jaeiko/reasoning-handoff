import json
from pathlib import Path

import pytest

from handoff.audit import audit_run
from handoff.cli import main
from handoff.core import atomic_json, digest
from handoff.exposure import exposure_audit
from handoff.judgment import conditional_accuracy, evidence_context, export_candidates
from handoff.runner import run

ROOT = Path(__file__).parents[1]
CONFIG = ROOT / "configs/pilot_qwen35.json"
CONFIG_V2 = ROOT / "configs/pilot_qwen35_v2.json"
DATA = ROOT / "tests/fixtures/synthetic.jsonl"
EVIDENCE_KEYS = {"pattern", "value", "start_char", "end_char", "text", "matches_gold", "strength"}


def _records(directory):
    return [json.loads(p.read_text(encoding="utf-8")) for p in (directory / "records").glob("*.json")]


@pytest.mark.parametrize("config", [CONFIG, CONFIG_V2])
def test_every_record_is_self_sufficient_for_offline_judgment(tmp_path, config):
    run(config, DATA, tmp_path, "mock", "all")
    provider, receiver = json.loads(config.read_text(encoding="utf-8"))["models"][:2]
    run(config, DATA, tmp_path, "mock", "online", provider=provider, receiver=receiver)
    items = {item["id"]: item for item in map(json.loads, DATA.read_text(encoding="utf-8").splitlines())}
    rows = _records(tmp_path)
    assert {r["condition"] for r in rows} >= {"solo_on", "handoff", "online_handoff", "online_solo_on"}
    for row in rows:
        item = items[row["item_id"]]
        assert row["gold"] == item["answer"] and row["kind"] == item["kind"]
        assert "correct" in row["evaluation"]
        transferred = row["condition"] in ("handoff", "self", "online_handoff")
        assert row["direction"] == (f"{row['provider']}->{row['receiver']}" if transferred else None)
        if transferred and row["status"] == "completed":
            prefix = row["prefix"]["text"]
            exposure = row["exposure"]
            # Full, unabridged detector output on the full prefix, any prompt version.
            assert exposure == exposure_audit(prefix, row["gold"], row["kind"])
            assert exposure["detector_version"] == 6
            assert all(set(e) == EVIDENCE_KEYS for e in exposure["evidence"])
            assert row["gold_surface_match"] is exposure["gold_surface_match"]
    assert audit_run(tmp_path, require_complete=False)["integrity_ok"]


def test_evidence_context_keeps_neighbouring_sentences():
    text = "First idea. Then the answer is (B) here. Last check! Unrelated tail."
    start = text.index("answer")
    context = evidence_context(text, start, start + len("answer is (B"))
    assert context["context_before"] == "First idea. Then the "
    assert context["context_after"] == ") here. Last check!"


def _fake_run(tmp_path):
    atomic_json(tmp_path / "manifest.json", {"fingerprint": "f"})
    items = [{"id": f"x/{i}", "question": f"Q{i}", "answer": "B", "kind": "choice"} for i in range(4)]
    atomic_json(tmp_path / "data_snapshot.json", {"items": items})
    prefixes = ["So the answer is B.", "Option B looks odd; check others.", "Nothing here.", "Plain."]
    correct = [True, True, False, True]
    for i, (prefix, ok) in enumerate(zip(prefixes, correct)):
        key = ["handoff", f"x/{i}", "p", "r", 1, 0.5]
        record = {"key": key, "fingerprint": "f", "item_id": f"x/{i}", "dataset": "x",
                  "condition": "handoff", "provider": "p", "receiver": "r", "seed": 1, "ratio": 0.5,
                  "status": "completed", "prefix": {"text": prefix},
                  "evaluation": {"answer": "B" if ok else "C", "correct": ok}}
        if i < 2:  # new schema carries the fields; older records must be completed
            record.update(gold="B", kind="choice", direction="p->r",
                          exposure=exposure_audit(prefix, "B", "choice"))
        atomic_json(tmp_path / "records" / (digest(key) + ".json"), record)
        solo = ["solo_off", f"x/{i}", "r", 1, False]
        atomic_json(tmp_path / "records" / (digest(solo) + ".json"), {
            "key": solo, "fingerprint": "f", "item_id": f"x/{i}", "dataset": "x",
            "condition": "solo_off", "provider": None, "receiver": "r", "seed": 1,
            "status": "completed", "evaluation": {"answer": "B", "correct": i % 2 == 0}})
    return tmp_path


def test_candidates_separate_selection_from_mention_and_never_decide(tmp_path):
    directory = _fake_run(tmp_path)
    summary = export_candidates(directory)
    rows = [json.loads(line) for line in (directory / "exposure_candidates.jsonl").read_text(encoding="utf-8").splitlines()]
    assert summary["candidates"] == 2 and summary["selection_candidates"] == 1 and summary["mention_only"] == 1
    by_item = {r["item_id"]: r for r in rows}
    assert by_item["x/0"]["candidate_class"] == "selection_candidate"
    assert by_item["x/1"]["candidate_class"] == "mention_only"
    assert all(r["judgment"] is None and r["prefix_text"] and r["question"] for r in rows)
    assert all("context_before" in e and "context_after" in e for r in rows for e in r["evidence"])


def test_conditional_accuracy_uses_group_exclusions_and_flags_solo_and_pending(tmp_path):
    directory = _fake_run(tmp_path)
    export_candidates(directory)
    pending = conditional_accuracy(directory)
    handoff = next(g for g in pending["groups"] if g["condition"] == "handoff")
    solo = next(g for g in pending["groups"] if g["condition"] == "solo_off")
    assert handoff["exclusion_set"] == "pending_judgment" and handoff["conditional_accuracy"] is None
    assert handoff["pending_judgments"] == 2 and handoff["accuracy_all"] == 0.75
    assert solo["exposure_applicable"] is False
    assert solo["exclusion_set"] == "structurally_empty_no_transferred_trace"
    assert solo["conditional_accuracy"] is None

    judged = directory / "judged.jsonl"
    rows = [json.loads(line) for line in (directory / "exposure_candidates.jsonl").read_text(encoding="utf-8").splitlines()]
    for row in rows:
        row["judgment"] = "exposed" if row["candidate_class"] == "selection_candidate" else "ambiguous"
        row["judgment_note"] = "mention without commitment" if row["judgment"] == "ambiguous" else None
    judged.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    main(["conditional-accuracy", str(directory), "--judgments", str(judged)])
    result = json.loads((directory / "conditional_accuracy.json").read_text(encoding="utf-8"))
    handoff = next(g for g in result["groups"] if g["condition"] == "handoff")
    assert handoff["exclusion_set"] == "judged_exposed"
    assert handoff["judged_exposed"] == 1 and handoff["judged_ambiguous"] == 1
    assert handoff["conditional_n"] == 3 and handoff["conditional_accuracy"] == pytest.approx(2 / 3)
    assert handoff["conditional_n_excluding_ambiguous"] == 2
    assert handoff["conditional_accuracy_excluding_ambiguous"] == 0.5
    assert [a["item_id"] for a in result["ambiguous"]] == ["x/1"]


def test_unknown_judgment_label_is_rejected(tmp_path):
    directory = _fake_run(tmp_path)
    export_candidates(directory)
    row = json.loads((directory / "exposure_candidates.jsonl").read_text(encoding="utf-8").splitlines()[0])
    row["judgment"] = "probably"
    (directory / "bad.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="알 수 없는 판정"):
        conditional_accuracy(directory, directory / "bad.jsonl")
