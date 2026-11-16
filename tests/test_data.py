import json
import sys
from collections import Counter
from types import SimpleNamespace

import pytest

from handoff.core import evaluate_output
from handoff.data import load_items, prepare


@pytest.fixture
def zebra_source(monkeypatch):
    rows = [
        {
            "id": f"p{puzzle}-q{question}",
            # Whitespace variants of a puzzle must remain in one partition.
            "puzzle": f"Puzzle {puzzle}: the same clues.".replace(" ", " " * (question + 1)),
            "question": f"Question {question}?",
            "choices": ["First", "Second"],
            "answer": "Second",
        }
        for puzzle in range(100)
        for question in range(3)
    ]
    calls = []

    def load_dataset(repo, subset, *, split, revision):
        calls.append((repo, subset, split, revision))
        return rows

    monkeypatch.setitem(sys.modules, "datasets", SimpleNamespace(load_dataset=load_dataset))
    return rows, calls


def test_zebra_holdout_is_disjoint_by_puzzle_independent_of_limit_and_seed(tmp_path, zebra_source):
    source, calls = zebra_source
    selected = {}
    for partition, seed in [("pilot", 17), ("evaluation", 99)]:
        small = tmp_path / f"{partition}-small.jsonl"
        prepare("zebralogic", small, 1, seed, partition)
        meta = json.loads((tmp_path / f"{partition}-small.jsonl.meta.json").read_text())
        assert meta["original_count"] == len(source)
        assert meta["source"]["partitioning"]["selection_seed_independent"] is True
        count = meta["eligible_count"]
        assert 1 < count < len(source)
        full = tmp_path / f"{partition}-full.jsonl"
        prepare("zebralogic", full, count, seed + 1000, partition)
        selected[partition] = load_items(full)
        assert load_items(small)[0]["id"] in {r["id"] for r in selected[partition]}
        # A third selection seed still cannot move a puzzle to the other pool.
        another = tmp_path / f"{partition}-another.jsonl"
        prepare("zebralogic", another, min(10, count), seed + 2000, partition)
        assert {r["id"] for r in load_items(another)} <= {r["id"] for r in selected[partition]}
    pilot, evaluation = selected["pilot"], selected["evaluation"]
    assert not {r["id"] for r in pilot} & {r["id"] for r in evaluation}
    assert not {r["puzzle_group_id"] for r in pilot} & {r["puzzle_group_id"] for r in evaluation}
    assert len(pilot) + len(evaluation) == len(source)
    assert set(Counter(r["puzzle_group_id"] for r in pilot + evaluation).values()) == {3}
    assert all(
        repo == "WildEval/ZebraLogic" and subset == "mc_mode" and split == "test" and revision
        for repo, subset, split, revision in calls
    )


def test_zebra_rejects_limit_larger_than_its_partition_without_writing(tmp_path, zebra_source):
    source, _ = zebra_source
    path = tmp_path / "oversize.jsonl"
    with pytest.raises(ValueError, match="가용 문항"):
        prepare("zebralogic", path, len(source), 17, "pilot")
    assert not path.exists()


def test_zebra_grades_the_label_for_the_original_choice_text(tmp_path, zebra_source):
    path = tmp_path / "zebra.jsonl"
    prepare("zebralogic", path, 1, 17, "pilot")
    item, = load_items(path)
    assert item["question"].splitlines()[-2:] == ["(A) First", "(B) Second"]
    assert item["answer"] == "B"
    for label, correct in [("B", True), ("A", False)]:
        text = f"<answer>{label}</answer>"
        result = evaluate_output({"text": text, "raw_text": text}, item, strict=True)
        assert result["correct"] is correct
    metadata = json.loads(path.with_suffix(".jsonl.meta.json").read_text())
    assert metadata["source"]["answer_preprocessing"] == "choice_text_to_label_v1"


@pytest.mark.parametrize("choices", [["First", "Other"], ["Second", "First", "Second"]])
def test_zebra_requires_one_matching_choice(tmp_path, zebra_source, choices):
    rows, _ = zebra_source
    rows[0]["choices"] = choices
    path = tmp_path / "invalid.jsonl"
    with pytest.raises(ValueError, match="일치하는 보기는 1개"):
        prepare("zebralogic", path, 1, 17, "pilot")
    assert not path.exists()


def test_prepare_preserves_existing_files(tmp_path, zebra_source):
    path = tmp_path / "existing.jsonl"
    path.write_text("user content\n")
    with pytest.raises(FileExistsError):
        prepare("zebralogic", path, 1, 17, "pilot")
    assert path.read_text() == "user content\n"


def test_prepare_rejects_unknown_partition_before_network_or_output(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "datasets", None)
    path = tmp_path / "bad.jsonl"
    with pytest.raises(ValueError, match="partition"):
        prepare("zebralogic", path, 1, 17, "typo")
    assert not path.exists()


def test_mmlupro_pilot_expansion_preserves_smoke_prefix_and_validation_holdout(tmp_path, monkeypatch):
    source = [
        {"question_id": i, "question": f"Question {i}?", "options": ["First", "Second"],
         "answer": "A", "category": "synthetic-routing-fixture"}
        for i in range(70)
    ]
    calls = []

    def load_dataset(repo, subset, *, split, revision):
        calls.append((repo, split, revision))
        return source

    monkeypatch.setitem(sys.modules, "datasets", SimpleNamespace(load_dataset=load_dataset))
    small, expanded, evaluation = (tmp_path / name for name in ("two.jsonl", "ten.jsonl", "test.jsonl"))
    prepare("mmlupro", small, 2, 20261022, "pilot")
    prepare("mmlupro", expanded, 10, 20261022, "pilot")
    prepare("mmlupro", evaluation, 10, 20261022, "evaluation")
    assert load_items(expanded)[:2] == load_items(small)
    assert len(load_items(expanded)) == 10
    assert all('/validation/' in r['id'] for r in load_items(expanded))
    assert not {r['id'] for r in load_items(expanded)} & {r['id'] for r in load_items(evaluation)}
    assert [call[1] for call in calls] == ["validation", "validation", "test"]
    assert len({call[2] for call in calls}) == 1


def test_mmlupro_removes_placeholders_and_preserves_the_correct_option(tmp_path, monkeypatch):
    source = [{
        "question_id": 10, "question": "Which option is correct?",
        "options": ["First", "N/A", "Correct", "N/A"], "answer": "C",
    }]
    monkeypatch.setitem(sys.modules, "datasets", SimpleNamespace(load_dataset=lambda *a, **k: source))
    path = tmp_path / "pilot.jsonl"
    prepare("mmlupro", path, 1, 20261022, "pilot")
    item, = load_items(path)
    assert item["question"].splitlines()[1:] == ["(A) First", "(B) Correct"]
    assert item["answer"] == "B"
    metadata = json.loads(path.with_suffix(".jsonl.meta.json").read_text())
    assert metadata["source"]["option_preprocessing"] == "remove_na_and_remap_answer_v1"


def test_mmlupro_rejects_a_gold_label_pointing_to_a_placeholder(tmp_path, monkeypatch):
    source = [{
        "question_id": 10, "question": "Which option is correct?",
        "options": ["First", "N/A"], "answer": "B",
    }]
    monkeypatch.setitem(sys.modules, "datasets", SimpleNamespace(load_dataset=lambda *a, **k: source))
    path = tmp_path / "invalid.jsonl"
    with pytest.raises(ValueError, match="정답이 실제 보기에 없습니다"):
        prepare("mmlupro", path, 1, 20261022, "pilot")
    assert not path.exists()
