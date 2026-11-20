import copy
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from handoff import aime25_inputs as repair
from handoff.controlled import prepare as prepare_run, verify
from handoff.core import digest, read_json, validate_text
from handoff.data import load_items, prepare


FIXTURE = Path(__file__).parent / "fixtures/aime25_tex_upstream.json"
CONFIG = Path(__file__).parents[1] / "configs/controlled_qwen3_v4.json"


@pytest.mark.parametrize("item", read_json(FIXTURE), ids=lambda item: item["id"])
def test_exact_pinned_source_questions_restore_fraction_and_triangle_commands(item):
    original = item["problem"]
    fixed, audit = repair.repair_question(original, item["id"], revision=repair.SOURCE_REVISION)
    count = 5 if str(item["id"]) == "18" else 1
    pattern, replacement = ("\triangle", "\\triangle") if str(item["id"]) == "19" else ("\x0crac", "\\frac")
    assert audit["replacement_count"] == count
    assert audit["original_question_digest"] == digest(original)
    assert audit["corrected_question_digest"] == digest(fixed)
    assert "\x0c" not in fixed and "\t" not in fixed
    assert fixed.count(replacement) == original.count(replacement) + count
    assert fixed == original.replace(pattern, replacement)
    validate_text(fixed)


@pytest.mark.parametrize("mutation", ["question", "revision", "already_fixed"])
def test_known_repair_fails_closed_on_unreviewed_source_changes(mutation):
    item = read_json(FIXTURE)[0]
    text, revision = item["problem"], repair.SOURCE_REVISION
    if mutation == "question":
        text += " Changed."
    elif mutation == "revision":
        revision = "unreviewed"
    else:
        text = text.replace("\x0crac", "\\frac")
    with pytest.raises(ValueError):
        repair.repair_question(text, item["id"], revision=revision)


def test_unaffected_latex_is_preserved_and_unexpected_controls_are_not_repaired():
    question = r"Compute $\frac{1}{2}$ + $\frac{1}{2}$."
    assert repair.repair_question(question, "0", revision=repair.SOURCE_REVISION) == (question, None)
    with pytest.raises(ValueError, match="U\\+000C"):
        repair.repair_question("Unexpected \x0crac", "0", revision=repair.SOURCE_REVISION)
    with pytest.raises(ValueError, match="탭 문자"):
        repair.repair_question("Unexpected \triangle", "0", revision=repair.SOURCE_REVISION)


@pytest.fixture
def cohort(tmp_path, monkeypatch):
    broken = {str(r["id"]): r for r in read_json(FIXTURE)}
    source_rows = [broken.get(str(i), {"id": str(i), "problem": f"Compute {i} plus zero.", "answer": str(i)})
                   for i in range(30)]
    monkeypatch.setitem(sys.modules, "datasets", SimpleNamespace(load_dataset=lambda *a, **k: source_rows))
    rows = [{"id": "aime2025/test/" + r["id"], "dataset": "aime2025", "kind": "integer",
             "question": r["problem"], "answer": r["answer"]} for r in source_rows]
    fixed = copy.deepcopy(rows)
    for r in fixed:
        r["question"] = r["question"].replace("\x0crac", "\\frac").replace("\triangle", "\\triangle")
    monkeypatch.setattr(repair, "LEGACY_ITEMS_DIGEST", digest(rows))
    monkeypatch.setattr(repair, "CORRECTED_ITEMS_DIGEST", digest(fixed))
    monkeypatch.setitem(__import__("handoff.controlled", fromlist=["INPUT_DIGESTS"]).INPUT_DIGESTS,
                        "aime2025", digest(fixed))
    source = tmp_path / "old/aime2025.jsonl"
    source.parent.mkdir()
    source.write_text("".join(json.dumps(r) + "\n" for r in rows))
    meta = {"source": {"repo": repair.SOURCE_REPO, "revision": repair.SOURCE_REVISION,
                       "subset": None, "split": "test"}, "count": 30,
            "ids": [r["id"] for r in rows], "content_sha256": digest(rows)}
    Path(str(source) + ".meta.json").write_text(json.dumps(meta))
    return source, rows, fixed


def test_frozen_repair_preserves_old_bytes_answers_ids_order_and_only_changes_three_questions(tmp_path, cohort):
    source, rows, fixed = cohort
    original, meta = source.read_bytes(), Path(str(source) + ".meta.json").read_bytes()
    output = tmp_path / "new/aime2025.jsonl"
    report = repair.repair_frozen(source, output)
    assert load_items(output) == fixed
    assert source.read_bytes() == original and Path(str(source) + ".meta.json").read_bytes() == meta
    assert report["changed_item_ids"] == ["aime2025/test/18", "aime2025/test/19", "aime2025/test/27"]
    assert report["source_preserved"] and report["count"] == 30
    saved = read_json(str(output) + ".meta.json")
    assert saved["source"]["question_preprocessing"] == repair.REPAIR_VERSION
    assert sum(r["replacement_count"] for r in saved["source"]["question_repairs"]) == 7
    assert saved["repair_provenance"]["original_content_digest"] == digest(rows)
    with pytest.raises(FileExistsError):
        repair.repair_frozen(source, output)
    assert load_items(output) == fixed


@pytest.mark.parametrize("corruption", ["answer", "metadata", "output_metadata_exists"])
def test_corruption_or_existing_metadata_is_rejected_without_creating_output(tmp_path, cohort, corruption):
    source, rows, _ = cohort
    output = tmp_path / "new/aime2025.jsonl"
    if corruption == "answer":
        rows[0]["answer"] = "999"
        source.write_text("".join(json.dumps(r) + "\n" for r in rows))
    elif corruption == "metadata":
        meta = read_json(str(source) + ".meta.json")
        meta["source"]["revision"] = "wrong"
        Path(str(source) + ".meta.json").write_text(json.dumps(meta))
    else:
        output.parent.mkdir()
        Path(str(output) + ".meta.json").write_text("existing")
    with pytest.raises((ValueError, FileExistsError)):
        repair.repair_frozen(source, output)
    assert not output.exists()


def test_normal_prepare_applies_same_versioned_repair_and_records_provenance(tmp_path, cohort):
    output = tmp_path / "normal/aime2025.jsonl"
    prepare("aime2025", output, 30, 20261022, "pilot")
    rows = load_items(output)
    assert all("\x0c" not in r["question"] for r in rows)
    meta = read_json(str(output) + ".meta.json")
    assert meta["source"]["question_preprocessing"] == repair.REPAIR_VERSION
    assert {r["item_id"] for r in meta["source"]["question_repairs"]} == {
        "aime2025/test/18", "aime2025/test/19", "aime2025/test/27"}


def test_aime_only_research_plan_keeps_all_30_items_all_controls_and_all_three_seeds(tmp_path, monkeypatch, cohort):
    source, _, _ = cohort
    output = tmp_path / "fixed/aime2025.jsonl"
    repair.repair_frozen(source, output)
    monkeypatch.setattr("handoff.controlled.revision", lambda: "new-code")
    directory = tmp_path / "run"
    plan = prepare_run(output.parent, CONFIG, directory, datasets=["aime2025"])
    assert plan["counts"] == {"aime2025": 30} and len(plan["cases"]) == 5400
    assert {c["seed"] for c in plan["cases"]} == {17, 29, 43}
    assert {c["dataset"] for c in plan["cases"]} == {"aime2025"}
    assert len({c["item_id"] for c in plan["cases"]}) == 30
    assert sum(c["kind"].startswith("online") for c in plan["cases"]) == 2520
    assert plan["source_results"] == "fresh_this_protocol_only"
    assert verify(directory)[0] == plan


@pytest.mark.parametrize("datasets", [[], ["aime2025", "aime2025"], ["unknown"]])
def test_dataset_selection_cannot_silently_drop_or_duplicate_a_cohort(tmp_path, datasets):
    with pytest.raises(ValueError):
        prepare_run(tmp_path, CONFIG, tmp_path / "run", datasets=datasets)


def test_selected_research_dataset_cannot_use_a_smaller_successful_subset(tmp_path):
    with pytest.raises(ValueError, match="전체 개발 문항"):
        prepare_run(tmp_path, CONFIG, tmp_path / "run", datasets=["aime2025"], counts={"aime2025": 2})


@pytest.mark.parametrize("field", ["question_preprocessing", "revision", "question_repairs"])
def test_corrected_question_hash_alone_cannot_hide_wrong_repair_provenance(tmp_path, cohort, field):
    source, _, _ = cohort
    output = tmp_path / "fixed/aime2025.jsonl"
    repair.repair_frozen(source, output)
    meta_path = Path(str(output) + ".meta.json")
    meta = read_json(meta_path)
    meta["source"][field] = "wrong"
    meta_path.write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="복원 버전"):
        prepare_run(output.parent, CONFIG, tmp_path / "run", datasets=["aime2025"])
    assert not (tmp_path / "run").exists()
