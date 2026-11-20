import json
import sys
from types import SimpleNamespace

import pytest

from handoff.core import question_prompt, validate_text
from handoff.data import load_items, prepare


def test_actual_aime27_formfeed_is_rejected_before_prompt_generation():
    item = {"id": "aime2025/test/27", "kind": "integer", "dataset": "aime2025",
            "question": "Express as $\x0crac{m}{n}$.", "answer": "248"}
    with pytest.raises(ValueError, match="U\\+000C"):
        question_prompt(item, 3)


@pytest.mark.parametrize("character", ["\x00", "\x0b", "\x0c", "\x1b", "\x7f"])
def test_prepared_input_load_reports_item_and_control_character(tmp_path, character):
    path = tmp_path / "bad.jsonl"
    row = {"id": "source/27", "dataset": "aime2025", "kind": "integer",
           "question": "Find " + character + "rac{m}{n}", "answer": "248"}
    path.write_text(json.dumps(row) + "\n")
    original = path.read_bytes()
    with pytest.raises(ValueError, match="source/27: .*U\\+"):
        load_items(path)
    assert path.read_bytes() == original


def test_prepare_rejects_malformed_upstream_without_leaving_an_output(tmp_path, monkeypatch):
    source = [{"id": 999, "problem": "Find $\x0crac{m}{n}$", "answer": "248"}]
    monkeypatch.setitem(sys.modules, "datasets", SimpleNamespace(load_dataset=lambda *a, **k: source))
    path = tmp_path / "new-input.jsonl"
    with pytest.raises(ValueError, match="U\\+000C"):
        prepare("aime2025", path, 1, 17, "pilot")
    assert not path.exists()
    assert not path.with_suffix(".jsonl.meta.json").exists()


def test_latex_backslashes_korean_newlines_and_tabs_remain_valid():
    validate_text("분수를 구하세요.\n\t$\\frac{m}{n}$\r\n끝.")
