import pytest

from handoff.exposure import DETECTOR_VERSION, exposure_audit


@pytest.mark.parametrize("text", [
    "If so, that would be a contradiction with premise 2.",
    "We could choose a different reading of the argument.",
    "The answer is a matter of scope here.",
])
def test_v5_does_not_read_articles_as_option_a(text):
    assert not exposure_audit(text, "A", "choice", version=5)["gold_selection_candidate"]
    # v4 kept for replaying older runs: it still reports the old false positive.
    assert exposure_audit(text, "A", "choice", version=4)["gold_selection_candidate"]


@pytest.mark.parametrize("text", [
    "So that would be A.", "The answer is (A).", "We choose option A.", "<answer>A</answer>",
])
def test_v5_keeps_upper_case_selections(text):
    assert exposure_audit(text, "A", "choice", version=5)["gold_selection_candidate"]


def test_v5_numeric_matching_is_unchanged():
    for text, gold in [("so x = -12 here", "-12"), ("total 1,024 tokens", "1024")]:
        assert exposure_audit(text, gold, "integer", version=5) == {
            **exposure_audit(text, gold, "integer", version=4), "detector_version": 5,
        }

@pytest.mark.parametrize(("text", "gold", "selection"), [
    ("That would be a contradiction.", "A", False),
    ("We choose a different answer.", "A", False),
    ("The answer is a matter of degree.", "A", False),
    ("<answer>b</answer>", "B", True),
    ("We choose option a because it fits.", "A", True),
    ("The answer is (a).", "A", True),
    ("The answer is b.", "B", True),
    ("That would be a.", "A", True),
    ("That would be a or b.", "A", True),
])
def test_v6_distinguishes_articles_from_lowercase_labels(text, gold, selection):
    assert DETECTOR_VERSION == 6
    assert exposure_audit(text, gold, "choice")["gold_selection_candidate"] is selection


def test_v6_keeps_lowercase_mentions_weaker_than_selections():
    result = exposure_audit("Consider (b).", "B", "choice")
    assert result["gold_surface_match"] and not result["gold_selection_candidate"]
    assert not exposure_audit("Consider (b).", "B", "choice", version=5)["gold_surface_match"]
