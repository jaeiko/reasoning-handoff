import pytest

from handoff.backend import MockTokenizer
from handoff.exposure import DETECTOR_VERSION, exposure_audit, first_appearance


@pytest.mark.parametrize(("text", "gold", "literal", "selection"), [
    ("2000 - 117 = 1883", "117", "117", False),
    ("2000-117 = 1883", "117", "117", False),
    ("2000 -117", "-117", None, False),
    ("x − 062", "62", "062", False),
    (r"(x + y)\,−\,117", "117", "117", False),
    ("x = total - 117", "117", "117", False),
    (r"\theta - 117", "117", "117", False),
    (r"x \times -117", "117", None, False),
    ("x - - 117", "-117", "- 117", False),
    ("the answer is -117", "117", None, False),
    ("the answer is − 117.", "-117", "− 117", True),
    (r"x = -\,117", "117", None, False),
    ("we obtain -117 here", "-117", "-117", False),
    ("x = 1.17e-2", "2", None, False),
    ("x = 1.17e-2", "0.0117", "1.17e-2", False),
    ("x = 1,117.25", "117", None, False),
    ("<answer>117</answer>", "117", "117", True),
    (r"\boxed{117}", "117", "117", True),
    ("The answer is 117 because it satisfies both inequalities.", "117", "117", True),
    ("The answer is 117 + 2.", "117", "117", False),
    (r"\boxed{117+2}", "117", "117", False),
])
def test_surface_spans_and_explicit_answers(text, gold, literal, selection):
    result = exposure_audit(text, gold, "integer")
    assert result["detector_version"] == DETECTOR_VERSION == 7
    assert result["gold_selection_candidate"] is selection
    assert result["gold_surface_match"] is (literal is not None)
    assert [text[e["start_char"]:e["end_char"]] for e in result["evidence"]] == (
        [literal] if literal is not None else []
    )


def test_versioned_replay_and_distinct_original_token_positions():
    text = "2000 - 117 = 1883. The final answer is 117."
    tokenizer = MockTokenizer()
    trace = {"ids": tokenizer.encode(text)}
    old = first_appearance(trace, tokenizer, "117", "integer", version=6)
    new = first_appearance(trace, tokenizer, "117", "integer")
    assert old["selection_candidate"] is None
    assert old["surface"]["tokens"] == text.rindex("117") + 3
    assert new["surface"]["tokens"] == text.index("117") + 3
    assert new["selection_candidate"]["tokens"] == old["surface"]["tokens"]
    assert not exposure_audit("2000 - 117", "117", "integer", version=6)["gold_surface_match"]
