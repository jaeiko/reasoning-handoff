import pytest

from handoff.exposure import DETECTOR_VERSION, exposure_audit


@pytest.mark.parametrize("text", [
    "If so, that would be a contradiction with premise 2.",
    "We could choose a different reading of the argument.",
    "The answer is a matter of scope here.",
])
def test_v5_does_not_read_articles_as_option_a(text):
    assert DETECTOR_VERSION == 5
    assert not exposure_audit(text, "A", "choice")["gold_selection_candidate"]
    # v4 kept for replaying older runs: it still reports the old false positive.
    assert exposure_audit(text, "A", "choice", version=4)["gold_selection_candidate"]


@pytest.mark.parametrize("text", [
    "So that would be A.", "The answer is (A).", "We choose option A.", "<answer>A</answer>",
])
def test_v5_keeps_upper_case_selections(text):
    assert exposure_audit(text, "A", "choice")["gold_selection_candidate"]


def test_v5_numeric_matching_is_unchanged():
    for text, gold in [("so x = -12 here", "-12"), ("total 1,024 tokens", "1024")]:
        assert exposure_audit(text, gold, "integer") == {
            **exposure_audit(text, gold, "integer", version=4), "detector_version": 5,
        }
