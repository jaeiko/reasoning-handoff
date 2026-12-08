import importlib.util
from pathlib import Path

_PATH = Path(__file__).resolve().parents[1] / "experiments/school_gpu_20261129/continuous_time/choice_selection.py"
_spec = importlib.util.spec_from_file_location("choice_selection", _PATH)
cs = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cs)

Q = ("Which catheter is longer?\n(A) Female catheters are longer\n(B) They are the same\n"
     "(C) Male catheters are longer than female catheters\n(D) Male catheters are thicker\n")


def cut(text, gold="C", question=Q):
    return cs.decide(text, gold, question)


def test_mentions_and_option_review_are_kept():
    text = ("Let me look at the options. Option A says female catheters are longer. "
            "Option C says male catheters are longer than female catheters. (C) is about length. "
            "Male catheters are longer than female catheters, which is anatomy. Now compare C and D.")
    assert cut(text)["action"] == "keep"


def test_rejection_and_questions_are_not_selection():
    text = "Is C correct? Maybe. But C is not correct because of X. If C is the answer, then B fails."
    assert cut(text)["action"] == "keep"


def test_cut_at_start_of_selecting_sentence():
    pre = "Option C mentions length. Anatomy matters here. "
    text = pre + "So the answer is C. Done."
    d = cut(text)
    assert d["action"] == "cut" and d["cut_char"] == len(pre)
    assert "answer is" not in text[:d["cut_char"]]


def test_various_commitments():
    for sentence in ("Therefore, the correct answer is (C).", "I'll go with option C.",
                     "C is correct.", "Option C seems right.", "So C.", "Thus, it's C.",
                     "\\boxed{C}", "The answer is male catheters are longer than female catheters.",
                     "Option C (male catheters are longer) is the best answer."):
        text = "Thinking about it. " + sentence
        d = cut(text)
        assert d["action"] == "cut", sentence
        assert d["cut_char"] == len("Thinking about it. "), sentence


def test_article_a_is_not_option_a():
    text = "So the answer is a catheter that is longer. I would choose a longer one."
    assert cs.decide(text, "A", Q)["action"] == "keep"
    assert cs.decide("So the answer is A.", "A", Q)["action"] == "cut"


def test_other_option_selection_is_not_gold_exposure():
    assert cut("So the answer is D.")["action"] == "keep"
    assert cut("D is correct. Wait, no. C is correct.")["cut_char"] == len("D is correct. Wait, no. ")


def test_first_selection_wins():
    text = "First pass done. C is correct. Then later, the answer is C."
    assert cut(text)["cut_char"] == len("First pass done. ")


def test_undecided_pairs_and_membership_are_not_selection():
    assert cut("So the correct answer would be C or D. Let me check.")["action"] == "keep"
    text = "Looking at the options, male catheters are longer than female catheters is one of them (option C)."
    assert cut(text)["action"] == "keep"
