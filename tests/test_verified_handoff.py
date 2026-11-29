import fcntl
import json
from pathlib import Path

import pytest

from handoff import verified_handoff as verified
from handoff import stage_queue
from handoff.backend import MockBackend, MockTokenizer
from handoff.controlled import (
    IntegrityError, Journal, STOP_INSTRUCTION, audit, monitor_live_handoff, plan_cases, prepare, run, validate,
)
from handoff.core import MODELS, atomic_json, digest, read_json
from handoff.stage_queue import qualify, review_verified
from handoff.stage_study import report, verified_handoff_metrics


ITEM = {
    "id": "aime2025/test/0", "dataset": "aime2025", "kind": "integer",
    "question": "Find the sum of the sizes of the two disjoint groups.", "answer": "13",
}
NEEDED = "The disjoint group sizes are 9 and 4."
SELF_NEEDED = "The disjoint group sizes are 8 and 5."


def config(provider, dataset="aime2025"):
    cfg = read_json(Path(__file__).resolve().parents[1] / "configs/pilot_mmlupro_evidence.json")
    del cfg["evidence_pilot"]
    cfg.update(stage_pilot=True, stage_protocol=verified.PROTOCOL, stage_provider=provider,
               online_datasets=[dataset], online_budgets=[],
               online_short_source_budget=None, full_thinking_tokens=None)
    return cfg


def first_stop(watcher, ids):
    return next(i for i in range(1, len(ids) + 1) if watcher(ids[:i]))


def test_independent_verifier_stops_before_answer_past_2048_without_marker():
    tok = MockTokenizer()
    trace = "A possible setup still leaves the group counts unresolved.\n" * 48 + NEEDED
    stream = tok.encode("<think>\n" + trace + " The answer is 13.")
    spec = MODELS["qwen3_4b"]

    watcher = verified.LiveVerifier(tok, spec, ITEM, lambda _: None)
    stop = first_stop(watcher, stream)
    assert stop == len(tok.encode("<think>\n" + trace + " ")) > 2048
    assert watcher.selected == trace.strip()
    assert verified.packet(watcher.selected, ITEM, watcher.reason, trace)[1] == verified.ACCEPTED


def test_inline_arithmetic_boundary_and_already_generated_answer_are_distinct():
    tok = MockTokenizer()
    spec = MODELS["qwen3_4b"]
    expression = "The answer is 9 + 4"
    watcher = verified.LiveVerifier(tok, spec, ITEM, lambda _: None)
    actual = "<think>\n" + expression + " ="
    stop = first_stop(watcher, tok.encode(actual + " 13."))
    assert stop == len(tok.encode(actual))
    assert watcher.selected == expression
    assert verified.packet(expression, ITEM, "ready", expression + " = 13")[0] == ""
    assert verified.certificate(ITEM, expression) == verified.certificate(
        {**ITEM, "answer": "999"}, expression,
    )


def test_live_numeric_boundary_does_not_split_decimal_operands():
    tok = MockTokenizer()
    spec = MODELS["qwen3_8b"]
    item = {"dataset": "mmlupro", "kind": "choice", "answer": "C",
            "question": "Find the unconditional mean.\n(A) 0.2\n(B) 0.4\n(C) 0.33\n(D) 0.3"}
    setup = "<think>\nμ = 0.2 + 0.4 μ\nSolve the equation for the mean:\n"
    expression = "μ = 0.2 / 0.6"
    watcher = verified.LiveVerifier(tok, spec, item, lambda _: None)
    stop = first_stop(watcher, tok.encode(setup + expression + " = 0.33."))
    assert stop == len(tok.encode(setup + expression + " ="))
    assert watcher.events[0]["proof"]["derived"] == "C"


def test_numeric_choice_needs_the_requested_subpopulation_and_not_its_complement():
    item = {"dataset": "mmlupro", "kind": "choice", "answer": "B",
            "question": "Find the proportion of individuals who carry the allele without disease.\n"
                        "(A) 1/400\n(B) 38/400"}
    setup = "The frequency of the disease is q² = 1/400."
    assert verified.certificate(item, setup) is None
    assert verified.certificate(item, setup + "\nThus 2pq = 2*(19/20)*(1/20).")["derived"] == "B"
    assert verified.gold_surface(item, r"This is \frac{19}{200}.")
    assert not verified.gold_surface(item, "The remaining calculation is 2*(19/20)*(1/20).")


def test_live_verifier_uses_completed_bindings_before_an_explanatory_definition():
    tok = MockTokenizer()
    item = {**ITEM, "question": r"Find $m+n$. Here $i=\sqrt{-1}$.", "answer": "77"}
    scenario = (
        "Let me try m = 70, n = 8. That trial does not fit.\n"
        "The sum reduces to 73/4. Therefore, m = 73, n = 4,"
    )
    stream = tok.encode("<think>\n" + scenario + " so m + n = 77.")
    watcher = verified.LiveVerifier(tok, MODELS["qwen3_8b"], item, lambda _: None)
    first_stop(watcher, stream)
    assert watcher.selected == scenario
    assert watcher.events[0]["proof"]["inputs"] == {"m": "73", "n": "4"}
    assert watcher.events[0]["proof"]["derived"] == "77"
    assert verified.packet(watcher.selected, item, watcher.reason, watcher.selected)[1] == verified.ACCEPTED
    assert verified.certificate({**item, "question": "Find $m+n$ if the stated condition holds."},
                                "m = 73, n = 4") is None
    expression = verified.certificate(item, "m = 73 and n = 4.\nThe requested sum. 73 + 4")
    assert expression["derived"] == "77"
    summed = verified.certificate({**item, "question": "Find $a+b.$"},
                                 "The area is 507√3, where a = 507 and b = 3.")
    assert summed["derived"] == "510"


def test_tentative_values_and_incomplete_calculations_are_not_certificates():
    bindings = {**ITEM, "question": "Find $a+b+c$."}
    assert verified.certificate(bindings, "a = 3. c = 4. Let me try b = 5,") is None
    assert verified.certificate(bindings, "a = 3. c = 4. This seems to suggest b = 5.") is None
    assert verified.certificate(ITEM, "Since I cannot simplify further, the sum is 6 + 7 =") is None
    assert verified.certificate(ITEM, "Since I cannot simplify further, the sum is 6 + 7") is None
    assert verified.certificate(ITEM, "Perhaps the final expression is 6 + 7.") is None
    assert verified.certificate(
        ITEM, "That was just a guess. The disjoint group sizes are 9 and 4.",
    )["derived"] == "13"


@pytest.mark.parametrize(("question", "partial", "complete", "gold"), [
    ("Find the number of values of $N$ for which the algorithm succeeds.",
     "The total number of values in the failure residues is 2 * 4.",
     "The number of successful values is 20 - 2 * 4.", "12"),
    ("Find the number of ways to draw $6$ segments of equal lengths so that they form a matching.",
     "In this case, for two cycles the total number is 2^2.",
     "Across all lengths, the number of ways to draw the segments is 2^2 + 5.", "9"),
])
def test_scoped_counts_skip_a_subcase_and_stop_on_the_requested_total(question, partial, complete, gold):
    item = {**ITEM, "question": question, "answer": gold}
    tok = MockTokenizer()
    watcher = verified.LiveVerifier(tok, MODELS["qwen3_8b"], item, lambda _: None)
    trace = partial + "\n" + complete
    assert verified.certificate(item, partial) is None
    assert verified.certificate({**item, "answer": "999"}, trace)["derived"] == gold
    emitted = "<think>\n" + trace + " "
    assert first_stop(watcher, tok.encode(emitted + f"The answer is {gold}.")) == len(tok.encode(emitted))
    assert verified.packet(watcher.selected, item, watcher.reason, trace)[1] == verified.ACCEPTED


def test_gold_number_detection_preserves_unevaluated_division():
    assert verified.gold_surface(ITEM, "The requested sum equals 13.0.")
    assert not verified.gold_surface(ITEM, "The requested sum is 39/3.")


@pytest.mark.parametrize("earlier", [
    "The subtotal is 13.",
    "In a smaller example, the answer is 13.",
    "There are 13 * 2 possible starting arrangements.",
])
def test_same_number_as_an_intermediate_does_not_block_the_handoff(earlier):
    tok = MockTokenizer()
    trace = earlier + "\n" + NEEDED
    watcher = verified.LiveVerifier(tok, MODELS["qwen3_4b"], ITEM, lambda _: None)
    first_stop(watcher, tok.encode("<think>\n" + trace + " The answer is 13."))
    assert watcher.selected == trace
    assert verified.gold_surface(ITEM, trace)
    assert verified.packet(trace, ITEM, watcher.reason, trace) == (trace, verified.ACCEPTED)
    for resolved in ("The requested sum equals 13.", "The requested subtotal is 13.",
                     "The sum is 9 + 4 = 13.",
                     "The answer is 13.", "In a small example, the final answer is 13."):
        assert verified.packet(trace, ITEM, "ready", trace + "\n" + resolved)[0] == ""


def test_equal_numeric_value_for_a_different_quantity_is_only_an_intermediate():
    item = {"kind": "choice", "dataset": "mmlupro", "answer": "B",
            "question": "Find the cost of the electricity.\n(A) 10 cents\n(B) 6 cents"}
    trace = "The voltage is 6 volts.\nThe total cost is 1.2 kWh * 5 cents/kWh."
    assert verified.gold_surface(item, trace)
    assert verified.packet(trace, item, "ready", trace) == (trace, verified.ACCEPTED)
    for computed in ("The requested cost is 6 cents.", "The product of energy and rate is 6 cents."):
        assert verified.packet(trace, item, "ready", trace + "\n" + computed)[0] == ""


@pytest.mark.parametrize("separator", ["\n", ", "])
def test_repeated_complete_options_then_bound_expression_is_pre_answer(separator):
    options = ["(A) 0.501", "(B) 0.757", "(C) 0.815"]
    item = {"kind": "choice", "dataset": "supergpqa", "answer": "B",
            "question": r"Suppose $x=\sqrt{17}/17$. What is the value of the scaled integral?"
                        + "\n" + "\n".join(options)}
    echoed = "Let me check the options again:\n" + separator.join(options) + "\n"
    scope = "After correcting the sign, the original expression is (2/π) * I = 1 - x. "
    bound = "So the value is 1 - x, where x = sqrt(17)/17."
    trace = echoed + scope + bound
    tok = MockTokenizer()
    watcher = verified.LiveVerifier(tok, MODELS["qwen3_4b"], item, lambda _: None)
    first_stop(watcher, tok.encode("<think>\n" + trace + " This gives 0.757, option B."))
    assert watcher.selected.rstrip(".") == trace.rstrip(".")
    assert watcher.events[0]["proof"]["kind"] == "bound_target_value"
    assert watcher.events[0]["proof"]["derived"] == "B"
    assert verified.packet(watcher.selected, item, watcher.reason, trace)[1] == verified.ACCEPTED
    assert verified.certificate(item, echoed + bound) is None
    assert verified.certificate(item, trace.replace("where x = sqrt(17)/17", "where x = 0.2")) is None
    assert verified.packet(trace, item, "ready", trace + "\nThe answer is option B.")[0] == ""
    assert verified.packet(trace, item, "ready", trace + "\nThe requested value is 0.757.")[0] == ""
    assert verified.packet(trace, item, "ready", trace + "\n(B) 0.757")[0] == ""


@pytest.mark.parametrize(("question", "choices", "statement"), [
    ("What does the electricity cost?", "(A) 10 cents\n(B) 6 cents",
     "So the total cost is 1.2 kWh × 5 cents/kWh."),
    ("What are the bank's actual reserves?", "(A) $50,000\n(B) $60,000",
     "The actual reserves would be 50,000 (required) + 10,000 (excess)."),
    ("Whatis the total number of straws used?", "(A) 45\n(B) 60",
     "So total straws would be 45 + 15."),
])
def test_final_choice_arithmetic_can_include_units_annotations_or_a_counted_object(question, choices, statement):
    item = {"dataset": "mmlupro", "kind": "choice", "answer": "B", "question": question + "\n" + choices}
    assert verified.certificate(item, statement)["derived"] == "B"
    assert not verified.gold_surface(item, statement)
    if "kWh" in statement:
        assert verified.certificate(item, statement.replace("/kWh", "/Wh")) is None
        assert verified.certificate(item, statement.replace("cents", "dollars")) is None


@pytest.mark.parametrize("dataset", ["mmlupro", "supergpqa"])
def test_calculation_choices_require_unique_mapping_and_hide_the_chosen_option(dataset):
    item = {"dataset": dataset, "kind": "choice", "answer": "B",
            "question": "Find the area.\n(A) 600\n(B) 1,200\n(C) 1,400"}
    prefix = "The requested area is 60 * 20."
    proof = verified.certificate(item, prefix)
    assert proof["derived"] == "B"
    assert verified.certificate({**item, "answer": "A"}, prefix) == proof
    assert verified.packet(prefix, item, "ready", prefix) == (prefix, verified.ACCEPTED)
    assert verified.packet(prefix, item, "ready", prefix + " Thus it is 1200.")[0] == ""
    assert verified.certificate({**item, "question": item["question"] + "\n(D) 1,200"}, prefix) is None


def test_currency_calculation_can_follow_its_caption_on_the_previous_line():
    item = {"dataset": "mmlupro", "kind": "choice", "answer": "B",
            "question": "What does the electricity cost?\n(A) 10 cents\n(B) 6 cents"}
    caption = "So total cost = Energy (kWh) * Cost per kWh."
    calculation = "So that's 1.2 kWh * 5 cents/kWh."
    prefix = caption + "\n\n" + calculation
    assert verified.certificate(item, prefix)["derived"] == "B"
    assert verified.packet(prefix, item, "ready", prefix)[1] == verified.ACCEPTED
    assert verified.certificate(item, calculation) is None
    assert verified.certificate(item, prefix.replace("/kWh", "/Wh")) is None


def test_named_quantity_can_be_transferred_when_its_variable_has_a_numeric_expression():
    item = {"dataset": "mmlupro", "kind": "choice", "answer": "B",
            "question": "Find the cost of the item.\n(A) $158.90\n(B) $174.23"}
    setup = "If I let the cost be some amount, let's call it C, then the markup would be 0.30 * C."
    expression = "So, C = 226.50 / 1.30."
    prefix = setup + "\n" + expression
    assert verified.certificate(item, prefix)["derived"] == "B"
    assert verified.packet(prefix, item, "ready", prefix)[1] == verified.ACCEPTED
    assert verified.certificate(item, expression) is None
    assert verified.certificate(item, prefix.replace("the cost", "the markup")) is None
    assert verified.certificate(item, setup + "\nLet C be the markup.\n" + expression) is None


def test_choice_combinations_are_checked_without_calculating_them_in_the_trace():
    item = {
        "dataset": "supergpqa", "kind": "choice", "answer": "B",
        "question": "Find the number of valid sets.\n(A) 34\n(B) 35\n(C) 36",
    }
    trace = r"The total number of valid sets is 2\binom{7}{3}/2."
    assert verified.certificate(item, trace)["derived"] == "B"
    assert not verified.gold_surface(item, trace)


def test_counting_cannot_be_stopped_by_arithmetic_describing_a_listed_option():
    item = {
        "dataset": "supergpqa", "kind": "choice", "answer": "B",
        "question": "Find the maximum number of ordered triples.\n(A) 585\n(B) 572",
    }
    draft = "Wait, but the answer choices go up to 585, which is 13*45."
    setup = "Each chosen triangle has one qualifying middle vertex and two endpoint orderings."
    calculation = "The maximum number of ordered triples is 2 * C(13, 3)."
    trace = "\n".join((draft, setup, calculation))
    assert verified.certificate(item, draft) is None
    tok = MockTokenizer()
    watcher = verified.LiveVerifier(tok, MODELS["qwen3_8b"], item, lambda _: None)
    actual = "<think>\n" + trace
    assert first_stop(watcher, tok.encode(actual + " The answer is option B.")) == len(tok.encode(actual))
    assert watcher.selected == trace
    assert verified.packet(trace, item, "ready", trace)[1] == verified.ACCEPTED


def test_constrained_extremum_requires_the_counted_property_and_an_attained_bound():
    item = {
        "dataset": "supergpqa", "kind": "choice", "answer": "J",
        "question": r"At most how many ordered triples of points $(A,B,C)$ exist such that $\angle ABC$ is obtuse?"
                    "\n(A) 585\n(J) 572",
    }
    draft = ("Let me check the total number of ordered triples: 13*12*11 = 1716. "
             "But the number of ordered triples where B is the middle point is 13*12*11 / 3.")
    target = "The maximum number of obtuse ordered triples is 2 * C(13, 3)."
    bound = "Each triangle has at most one obtuse angle and contributes at most two endpoint orderings."
    attainment = ("The upper bound is attained by placing all points on a short circular arc, "
                  "where every middle point makes an obtuse angle with the two endpoints.")
    assert verified.certificate(item, draft) is None
    assert verified.certificate(item, bound + "\n" + target) is None
    for provisional in ("Can the upper bound be attained by choosing these points?",
                        "The upper bound is not attained by choosing these points."):
        assert verified.certificate(item, bound + "\n" + provisional + "\n" + target) is None
    assert verified.certificate(item, attainment + "\n" + draft) is None
    assert verified.certificate(item, attainment + "\n" + target.replace("obtuse ", "")) is None

    trace = "\n".join((draft, bound, attainment, target))
    tok = MockTokenizer()
    watcher = verified.LiveVerifier(tok, MODELS["qwen3_8b"], item, lambda _: None)
    actual = "<think>\n" + trace
    assert first_stop(watcher, tok.encode(actual + " The answer is option J.")) == len(tok.encode(actual))
    assert watcher.selected == trace
    proof = watcher.events[0]["proof"]
    assert proof["kind"] == "attained_constrained_count"
    assert proof["attainment"] == attainment
    assert proof["derived"] == "J"
    assert verified.certificate({**item, "answer": "A"}, trace) == proof
    assert verified.packet(trace, item, watcher.reason, trace)[1] == verified.ACCEPTED


def test_geometry_vertex_does_not_stop_choice_reasoning_before_the_calculation():
    item = {
        "dataset": "supergpqa", "kind": "choice", "answer": "C",
        "question": "Find the maximum number of ordered triples.\n(A) 286\n(B) 312\n(C) 572",
    }
    setup = "For a circle, if we choose B as the middle point, consider the angle at B."
    calculation = "The maximum number of ordered triples is 2 * C(13, 3)."
    prefix = setup + "\n" + calculation
    tok = MockTokenizer()
    watcher = verified.LiveVerifier(tok, MODELS["qwen3_4b"], item, lambda _: None)
    actual = "<think>\n" + prefix
    assert first_stop(watcher, tok.encode(actual + " Therefore, I choose C.")) == len(tok.encode(actual))
    assert watcher.selected == prefix
    assert not verified.answer_cue(item, "For a circle, if we choose B")
    assert not verified.answer_cue(item, "We choose B as the middle point.")
    assert verified.packet(prefix, item, watcher.reason, prefix)[1] == verified.ACCEPTED
    for answer in ("Therefore, I choose C.", "Choose option C", "That should be choice C.",
                   "The correct answer is **(C)**."):
        assert verified.answer_cue(item, answer)
        assert verified.packet(prefix, item, "ready", answer + "\n" + prefix)[0] == ""


def test_answer_to_small_example_does_not_end_numeric_choice_reasoning():
    item = {
        "dataset": "supergpqa", "kind": "choice", "answer": "C",
        "question": "Find the maximum number of ordered triples.\n(A) 528\n(B) 568\n(C) 572",
    }
    example = "Let me check with n=3. If the triangle is obtuse, so the answer is 1."
    calculation = "The maximum number of ordered triples is 2 * C(13, 3)."
    text = example + "\n" + calculation
    tok = MockTokenizer()
    watcher = verified.LiveVerifier(tok, MODELS["qwen3_4b"], item, lambda _: None)
    actual = "<think>\n" + text
    assert first_stop(watcher, tok.encode(actual + " The answer is 572.")) == len(tok.encode(actual))
    assert watcher.selected == text
    assert not verified.answer_cue(item, example)
    assert verified.answer_cue(item, "The answer is 572.")
    assert verified.answer_cue(item, "The answer is 568.")
    assert verified.answer_cue(item, "The final answer is 1.")
    assert verified.answer_cue(ITEM, "The answer is 1.")


def test_smallest_positive_integer_uses_the_completed_threshold_before_option_evaluation():
    item = {
        "dataset": "supergpqa", "kind": "choice", "answer": "C",
        "question": "Given a positive integer $x$, determine the smallest $x$ such that $|d''_x(0)| > 13357$."
                    "\n(A) 32\n(B) 33\n(C) 34\n(D) 35",
    }
    setup = "The absolute second derivative is the sum of squares from 1 to x.\n"
    inequality = "I need to find the smallest x such that x(x + 1)(2x + 1)/6 > 13357."
    prefix = setup + inequality
    tok = MockTokenizer()
    watcher = verified.LiveVerifier(tok, MODELS["qwen3_4b"], item, lambda _: None)
    actual = "<think>\n" + prefix + " "
    assert first_stop(watcher, tok.encode(actual + "Now evaluate the choices, including 34.")) == len(tok.encode(actual))
    assert watcher.selected == prefix
    assert watcher.events[0]["proof"]["derived"] == "C"
    assert verified.packet(prefix, item, "ready", prefix)[1] == verified.ACCEPTED
    assert verified.certificate(item, setup) is None
    assert verified.certificate(item, prefix.replace("13357", "13358")) is None
    assert verified.certificate(item, prefix.replace("2x", "2y")) is None
    assert verified.certificate(item, prefix.replace("x(x + 1)(2x + 1)/6", "|d''_x(0)|")) is None
    assert verified.certificate({**item, "question": item["question"].replace("(C) 34", "(C) 30")}, prefix) is None


def test_symbolic_choice_needs_every_numeric_binding():
    item = {"dataset": "supergpqa", "kind": "choice", "answer": "C",
            "question": r"Find $\lfloor \frac{S}{10^{n-2}}\rfloor$" + "\n(A) 19\n(B) 21\n(C) 20"}
    assert verified.certificate(item, "Therefore, S = 2098.") is None
    proof = verified.certificate(item, "Therefore, S = 2098 and n = 4.")
    assert proof["inputs"] == {"S": "2098", "n": "4"}
    assert proof["derived"] == "C"


def test_intermediate_divisors_and_unrelated_geometry_are_not_finishable_targets():
    base = {**ITEM, "question": "Find the sum of all admissible bases b.", "answer": "70"}
    setup = "The possible D values are 28 and 56."
    assert verified.certificate(base, setup) is None
    assert verified.certificate(base, setup + "\nThe possible bases are 21 and 49.")["derived"] == "70"

    geometry = {**ITEM, "question": "Given a triangle ABC, find the area of heptagon AFNBCEM.",
                "answer": "588"}
    earlier = "I need the area of the heptagon AFNBCEM. Thus AB is AD + DE + EB = 4 + 16 + 8"
    assert verified.certificate(geometry, earlier) is None
    assert verified.certificate(
        geometry, "For area of the heptagon, point M is at (2p/7 - 4,",
    ) is None
    assert verified.certificate(
        geometry, earlier + "\nThe area of heptagon AFNBCEM is 288*49/24.",
    )["derived"] == "588"


def test_remainder_certificate_requires_the_requested_operand_and_modulus():
    item = {**ITEM, "question": "Find the remainder when $N$ is divided by $1000$.", "answer": "16"}
    probe = "Let me check for modulus 9. Let me compute x³ mod 9 for x from 0 to 8:\n0³"
    assert verified.certificate(item, probe) is None
    assert verified.certificate(item, "The final remainder mod 9 is 12 + 4.") is None
    assert verified.certificate(item, "x mod 1000 = 12 + 4.") is None
    assert verified.certificate(item, "The final remainder is 12 + 4.")["derived"] == "16"
    assert verified.certificate(item, "N mod 1000 = 12 + 4.")["derived"] == "16"
    derived = verified.certificate(item, "Therefore, N = 252 + 504 + 1260.")
    assert derived["kind"] == "remainder_from_derived_total"
    assert derived["derived"] == "16"


def test_number_of_such_objects_binds_arithmetic_to_the_counted_object():
    item = {**ITEM, "question": "Find the number of such colorings.", "answer": "82"}
    shape = ("We need the total number of ways to color the segments. "
             "Therefore, the total number of unit segments is 6 + 6.")
    assert verified.certificate(item, shape) is None
    assert verified.certificate(
        item, shape + " The total number of valid colorings is 40 + 42.",
    )["derived"] == "82"


def test_live_polygon_area_cut_follows_the_requested_shoelace_difference():
    item = {**ITEM, "question": r"Find the area of heptagon $AFNBCEM$.", "answer": "588"}
    irrelevant = (
        "Heptagon AFNBCEM is requested.\n"
        "Using the shoelace formula for quadrilateral D-E-G-F.\n"
        "Sum1 = 1300\nSum2 = 52\nSum1 - Sum2 = 1300 - 52\n"
    )
    method = (
        "The vertices of heptagon AFNBCEM are known.\n"
        "For the area of this heptagon, we can use the shoelace formula.\n"
        "Sum1 = 1416 - 30p/7\nSum2 = 240 - 30p/7\n"
    )
    difference = "Therefore, Sum1 − Sum2 = (1416 - 30p/7) - (240 - 30p/7) = 1416 − 240"
    tok = MockTokenizer()
    watcher = verified.LiveVerifier(tok, MODELS["qwen3_4b"], item, lambda _: None)
    prefix = irrelevant + method + difference
    opening = "<think>\n"
    suffix = " = 1176\nTherefore, the area is |1176| / 2 = 588."
    assert first_stop(watcher, tok.encode(opening + prefix + suffix)) == len(tok.encode(opening + prefix + " ="))
    assert watcher.selected == prefix
    assert watcher.events[0]["proof"]["derived"] == "588"
    assert verified.certificate(item, method + "Therefore, the area is |1176| / 2")["derived"] == "588"
    assert verified.certificate(item, irrelevant + "Therefore, the area is |1248| / 2") is None


def test_live_polygon_area_cut_accepts_all_the_cyclic_terms_for_the_requested_shape():
    item = {**ITEM, "question": r"Find the area of heptagon $AFNBCEM$.", "answer": "588"}
    values = (0, -240, 840, 1176, -840, 240, 0)
    setup = "For heptagon AFNBCEM, compute the shoelace sum.\n" + "\n".join(
        f"Term{i}: cross product = {value}" for i, value in enumerate(values, 1)
    )
    formula = "\nSo total Sum = Term1 + Term2 + Term3 + Term4 + Term5 + Term6 + Term7\n\n"
    arithmetic = "= 0 + (−240) + 840 + 1176 + (−840) + 240 + 0"
    prefix = setup + formula + arithmetic
    tok = MockTokenizer()
    watcher = verified.LiveVerifier(tok, MODELS["qwen3_8b"], item, lambda _: None)
    actual = "<think>\n" + prefix + "\n"
    assert first_stop(watcher, tok.encode(actual + "Area is 1/2 * |1176| = 588.")) == len(tok.encode(actual))
    assert watcher.selected == prefix
    assert watcher.events[0]["proof"]["derived"] == "588"
    assert verified.certificate(item, prefix.removesuffix(" + 0")) is None
    assert verified.certificate(item, prefix.replace("heptagon AFNBCEM", "heptagon QWERTYU")) is None
    assert verified.certificate(item, setup + "\nTherefore, area is 1/2 * |1176|")["derived"] == "588"


@pytest.mark.parametrize("dataset", list(verified.DATASETS))
@pytest.mark.parametrize("self_stop", [False, True])
def test_first_five_handoffs_and_direct_controls_precede_solo_generation(dataset, self_stop):
    cfg = config("qwen3_8b", dataset)
    if self_stop:
        cfg["stage_self_stop"] = True
    items = [{**ITEM, "dataset": dataset, "id": f"{dataset}/test/{i}"} for i in range(6)]
    if dataset != "aime2025":
        for item in items:
            item.update(kind="choice", question="Find the area.\n(A) 12\n(B) 13", answer="B")
    planned = plan_cases(validate(cfg), items)
    tags = [condition.get("stage_cut") for condition in planned]
    assert tags[:10] == [verified.METHOD, "no_hint"] * 5
    assert len(planned) == (24 if self_stop else 18)
    assert sum(condition["kind"] == "online_solo" for condition in planned) == 6
    assert sum(condition["kind"] == "online_self" for condition in planned) == (6 if self_stop else 0)


def test_unavailable_donor_traces_are_counted_without_stopping_the_experiment(tmp_path):
    monitor = {"attempted": 0, "delivered": 0, "consecutive_without_transfer": 0}
    row = {"condition": {"stage_cut": verified.METHOD}, "record_digest": "example",
           "stage_disposition": "no_verified_boundary"}
    for _ in range(4):
        monitor_live_handoff(tmp_path, row, monitor)
    reported = read_json(tmp_path / "handoff-verification-progress.json")
    assert reported["attempted"] == reported["consecutive_without_transfer"] == 4
    assert reported["delivered"] == 0
    monitor_live_handoff(tmp_path, {**row, "transferred_text": NEEDED}, monitor)
    assert monitor["attempted"] == 5 and monitor["delivered"] == 1
    assert monitor["consecutive_without_transfer"] == 0


def test_handoff_accuracy_counts_only_confirmed_receipt():
    delivered = {
        "status": "completed", "evaluation": {"correct": False}, "transferred_text": NEEDED,
        "stages": [{"name": "receiver_solve", "prompt": NEEDED + "\n</think>", "generation": {}}],
        "cost": {"metrics_complete": True, "input_tokens": 150, "output_tokens": 50,
                 "request_seconds": 1.5, "observed_pipeline_seconds": 2.0},
    }
    fallback = {**delivered, "evaluation": {"correct": True}, "transferred_text": "",
                "used_no_hint_fallback": True, "stage_disposition": "answer_cue_before_verified_boundary"}
    unavailable_receiver = {**delivered, "status": "unavailable", "stages": []}
    results = verified_handoff_metrics([delivered, fallback, unavailable_receiver])
    assert results["delivery_rate"] == 1 / 3
    assert results["no_hint_fallbacks"] == 1
    assert results["not_delivered_by_reason"] == {fallback["stage_disposition"]: 1, "unavailable": 1}
    assert results["actual_handoffs"]["denominator"] == 1
    assert results["actual_handoffs"]["protocol_correct"] == 0
    assert results["actual_handoffs"]["mean_total_tokens"] == 200


@pytest.mark.parametrize("decision", ["accepted", "rejected", "wrong_record"])
def test_bidirectional_queue_waits_for_every_actual_content_review(tmp_path, monkeypatch, decision):
    roots = [tmp_path / model for model in ("qwen3_4b", "qwen3_8b")]
    names = [f"{dataset}-{cap}" for dataset, cap in stage_queue.scheduled(verified.PROTOCOL)]
    lock = tmp_path / "gpu.lock"
    started = []
    for root in roots:
        for name in names:
            (root / name).mkdir(parents=True)
        atomic_json(root / "queue.json", {"stage_provider": root.name, "revision": "test",
                    "stage_protocol": verified.PROTOCOL, "jobs": [{"name": name} for name in names]})

    def verify_job(path):
        return {"fingerprint": str(path), "files": {path.name: "same"}, "session": "test"}, {}, []

    def qualify_job(path, count):
        assert count == 2 * verified.FIRST_PAIRS
        return {"verified_records": [str(path)]}

    def run_job(root, _queue, job, status, state, *, resume_verified):
        started.append((job["name"], root.name, resume_verified))
        status["jobs"][job["name"]] = "complete" if resume_verified else "awaiting_semantic_review"
        atomic_json(state, status)

    order = [(name, root.name) for name in names for root in roots]
    initial = [(*job, False) for job in order]

    def finish_reviews_after_wait(_seconds):
        assert started == initial
        with lock.open("a") as handle:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        jobs = [root / name for root in roots for name in names]
        for path in jobs:
            outcome = decision if path == jobs[-1] else "accepted"
            atomic_json(path / stage_queue.REVIEW_FILE, {"protocol": str(path),
                        "reviewed_records": ["stale" if outcome == "wrong_record" else str(path)],
                        "decision": "accepted" if outcome == "wrong_record" else outcome,
                        "content_review": "Checked arithmetic and answer exposure."})

    monkeypatch.setattr(stage_queue, "verify", verify_job)
    monkeypatch.setattr(stage_queue, "qualify", qualify_job)
    monkeypatch.setattr(stage_queue, "revision", lambda: "test")
    monkeypatch.setattr(stage_queue, "_run_queued_job", run_job)
    monkeypatch.setattr(stage_queue.time, "sleep", finish_reviews_after_wait)
    if decision == "accepted":
        stage_queue.run_bidirectional(roots, lock)
        assert started == initial + [(*job, True) for job in order]
    else:
        with pytest.raises(IntegrityError, match="did not pass content review"):
            stage_queue.run_bidirectional(roots, lock)
        assert started == initial


@pytest.mark.parametrize("provider", ["qwen3_4b", "qwen3_8b"])
@pytest.mark.parametrize(("ready", "self_ready"), [
    (False, None), (True, None), (True, True), (True, False), (False, True),
])
def test_verified_queue_requires_a_real_packet_and_preserves_receiver_contract(
        tmp_path, monkeypatch, provider, ready, self_ready):
    original_generate = MockBackend.generate
    original_template = MockTokenizer.apply_chat_template

    def native_qwen(self, *args, **kwargs):
        rendered = original_template(self, *args, **kwargs)
        return rendered.removesuffix("<think>\n") if kwargs.get("enable_thinking") else rendered

    def generate(self, prompt, cap, *args, watch_thought=None, **kwargs):
        result = original_generate(self, prompt, cap, *args, **kwargs)
        if watch_thought is not None:
            failure = "One group count still has to be derived."
            if self.spec.key == provider:
                draft = NEEDED if ready else failure
            else:
                draft = SELF_NEEDED if self_ready else failure
            raw = self.spec.opening + "\n" + draft + " The answer is 13."
            ids = self.tokenizer.encode(raw)
            ids = ids[:first_stop(watch_thought, ids)]
            raw = self.tokenizer.decode(ids)
            result.update(ids=ids, raw_text=raw, text=raw, output_tokens=len(ids),
                          finish_reason="observer_stop")
        return result

    monkeypatch.setattr(MockTokenizer, "apply_chat_template", native_qwen)
    monkeypatch.setattr(MockBackend, "generate", generate)
    cfg = config(provider)
    if self_ready is not None:
        cfg["stage_self_stop"] = True
    atomic_json(tmp_path / "config.json", cfg)
    (tmp_path / "aime2025.jsonl").write_text(json.dumps(ITEM) + "\n")
    atomic_json(tmp_path / "aime2025.jsonl.meta.json", {"content_sha256": digest([ITEM])})
    path = tmp_path / "run"
    plan = prepare(tmp_path, tmp_path / "config.json", path, datasets=["aime2025"],
                   counts={"aime2025": 1}, purpose="canary")
    run(path, "mock", max_cases=2)
    assert audit(path)["integrity_ok"]
    handoff = Journal(path, plan, "mock").get(plan["cases"][0])
    donor, receiver = handoff["stages"]
    assert donor["budget"] == donor["context_limit"] - donor["input_tokens"]
    assert receiver["prompt"].endswith(STOP_INSTRUCTION + "\n</think>\n\n")
    assert handoff["cost"]["verification_input_tokens"] == 0
    assert handoff["cost"]["input_tokens"] == (
        sum(s["input_tokens"] for s in handoff["stages"]) + handoff["cost"]["verification_input_tokens"]
    )
    if ready:
        assert handoff["transferred_text"] == NEEDED
        assert handoff["handoff_verification"]["certificates"][0]["proof"]["derived"] == "13"
        qualification = qualify(path, 2)
        assert qualification["verified_records"] == [handoff["record_digest"]]
        assert qualification["initial_results"][verified.METHOD]["delivered_hints"] == 1
        assert qualification["verified_handoff"]["actual_handoffs"]["denominator"] == 1
        review_verified(path, "Both disjoint counts are known; only addition remains.")
        assert read_json(path / "semantic-review.json")["protocol"] == plan["fingerprint"]
    else:
        assert handoff["used_no_hint_fallback"]
        with pytest.raises(IntegrityError, match="No verified hint reached"):
            qualify(path, 2)

    run(path, "mock", resume=True)
    result, labels = report(path)
    assert result["fully_paired_item_seeds"] == 1
    verified_results = result["verified_handoff"]
    assert verified_results["fully_paired_item_seeds"] == int(ready)
    assert verified_results["no_hint_fallbacks"] == int(not ready)
    comparison = verified_results["fully_paired_actual_handoffs"]
    expected = {verified.METHOD, "solo_full", "no_hint"}
    if self_ready is not None:
        expected.add("self_stop")
        own_condition, = (c for c in plan["cases"] if c["kind"] == "online_self")
        assert own_condition["provider"] == own_condition["receiver"] == receiver["model"]
        assert own_condition["seed"] == handoff["condition"]["seed"]
        own = Journal(path, plan, "mock").get(own_condition)
        assert own["stages"][0]["model"] == own["stages"][1]["model"] == receiver["model"]
        assert own["stages"][1]["prompt"].endswith(STOP_INSTRUCTION + "\n</think>\n\n")
        assert own.get("transferred_text", "") == (SELF_NEEDED if self_ready else "")
        assert own["cost"]["input_tokens"] == sum(s["input_tokens"] for s in own["stages"])
        assert own["cost"]["output_tokens"] == sum(s["generation"]["output_tokens"] for s in own["stages"])
        assert result["self_stop"]["delivered"] == int(self_ready)
        assert result["self_stop"]["both_delivered_item_seeds"] == int(ready and self_ready)
        both = result["self_stop"]["both_delivered"]
        assert all(m["denominator"] == 1 if ready and self_ready else m is None for m in both.values())
    assert set(comparison) == expected
    assert all(m["denominator"] == 1 if ready else m is None for m in comparison.values())
    if ready:
        for label in labels["labels"].values():
            label.update(decision="exposed", reason="Test the reviewed cohort filter.")
        review = path / "exposure-review.json"
        atomic_json(review, labels)
        reviewed = report(path, review)[0]
        assert all(m is None for m in reviewed["verified_handoff"]["exclude_exposed"].values())
        if self_ready is not None:
            assert all(m is None for m in reviewed["self_stop"]["both_delivered_exclude_exposed"].values())


def test_subtraction_operands_and_negative_answers_are_distinct_in_source_review():
    for expr in ("2000-13", "2000 - 13", "2000 −13"):
        assert verified.gold_surface(ITEM, expr)
        assert not verified.unresolved_gold_mention(ITEM, expr)
    assert not verified.gold_surface(ITEM, "The answer is - 13.")
    choice = {"kind": "choice", "question": "Which?\n(A) 13\n(B) 21", "answer": "A"}
    assert not verified.gold_surface(choice, "The answer is -13.")
