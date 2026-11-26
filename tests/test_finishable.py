import pytest

from handoff import finishable as policy, finishable_study as study, verified_handoff as v, visible_finish
from handoff.backend import MockTokenizer
from handoff.controlled import Journal
from handoff.core import MODELS, digest


ITEM = {"id": "aime2025/test/0", "kind": "integer", "dataset": "aime2025",
        "question": "Let $a$, $b$, and $c$ be integers where $a$, $b$, and $c$ are positive integers. Find $a+b+c$."}


def test_live_rejects_invalid_binding_and_waits_for_repair():
    tok = MockTokenizer()
    trace = "<think>\na = -3. b = 41. c = 6. After correcting the sign, a = 15. The answer is 62."
    watch = v.LiveVerifier(tok, MODELS["qwen3_4b"], ITEM, lambda w: None, reject_candidate=policy.reject_candidate)
    ids = tok.encode(trace)
    assert next(i for i in range(1, len(ids) + 1) if watch(ids[:i])) < len(ids)
    assert watch.rejections and "a=-3" in watch.rejections[0]["reason"]
    proof = watch.events[-1]["proof"]
    assert proof["inputs"]["a"] == "15"
    text, why = policy.packet(ITEM, watch.selected, watch.selected, watch.reason, proof)
    assert why == v.ACCEPTED and text.endswith("15+41+6.") and "62" not in text


def test_unconstrained_variables_and_example_values():
    proof = {"expression": "a+4", "inputs": {"a": "-3"}}
    assert not policy.reject_candidate({**ITEM, "question": "Let $a$ be real. Find $a+4$."}, "", proof)
    assert not policy.reject_candidate(ITEM, "An unrelated example uses a = -3.", {**proof, "inputs": {"a": "2"}})
    assert policy.explicit_domains("For a positive integer n, find n+2")["n"] == ("positive", True)


def test_target_operation_and_assisted_operand_are_kept_separate():
    item = {**ITEM, "question": "Find the remainder when $N$ is divided by $1000$."}
    prefix = "Adding all three groups gives N = 252 + 504 + 1260."
    proof = v.certificate(item, prefix)
    assert proof["derived"] == "16"
    first, _ = policy.packet(item, prefix, prefix, "ready", proof)
    assert first == "The requested final calculation is (252 + 504 + 1260)%1000."
    second, assist = policy.assisted_packet(item, first, proof)
    assert assist["value"] == "2016" and "2016" in second and "2016" not in first
    simple = {"expression": "51+67-1", "derived": "117"}
    assert policy.assisted_packet(item, "Compute 51+67-1.", simple) == ("Compute 51+67-1.", None)
    same_value = {"expression": "(15+4)/1", "derived": "19"}
    assert policy.assisted_packet(item, "Compute (15+4)/1.", same_value)[1] is None
    assert policy.packet(item, prefix, prefix + " The final answer is 16.", "ready", proof)[0] == ""


def test_visible_limits_and_blinded_selection():
    visible_finish.validate_work(lines=1, work_limit=96)
    with pytest.raises(ValueError):
        visible_finish.validate_work(lines=96, work_limit=1)
    with pytest.raises(TypeError):
        visible_finish.validate_work(1, 96)
    assert policy.public_item({**ITEM, "answer": "123"}) == policy.public_item({**ITEM, "answer": "234"})


def test_same_source_for_four_conditions_and_no_duplicate_allocation(tmp_path):
    cases = study.schedule({"aime2025": [ITEM]}, [17])
    assert len(cases) == 14 == len({digest(c) for c in cases})
    assert {c["kind"] for c in cases} == {"donor","cross","cross_assisted","self_early","direct","line_no_hint","full"}
    plan = {"cases": cases, "fingerprint": "fixed"}
    journal = Journal(tmp_path, plan, "transformers")
    source, cross, assisted = cases[:3]
    journal.start(source)
    src = journal.finish("completed", transferred_text="Compute 51+67-1.",
                         certificate={"expression":"51+67-1", "derived":"117"}, stage_disposition=v.ACCEPTED)
    journal.start(cross)
    study.attach_source(journal, src)
    reference = journal.finish("completed", transferred_text=src["transferred_text"], posthoc_exposure=False,
                               observed_wall_seconds=1, evaluation={"correct":True,"output_contract_valid":True})
    row = study.one(journal, assisted, {**ITEM, "answer": "117"}, {cross["receiver"]:None}, {})
    assert row["identical_pipeline_reference"] == reference["record_digest"]
    assert row["evaluation"] == reference["evaluation"] and row["cost"]["observed_pipeline_seconds"] == reference["cost"]["observed_pipeline_seconds"]


def test_mmlupro_checks_its_quantitative_selection():
    import csv
    from handoff.controlled import IntegrityError, sha
    with study.COHORT.open() as file:
        ids = [int(r["question_id"]) for r in csv.DictReader(file, delimiter="\t") if r["split"] == "test"]
    items = [{"id": f"mmlupro/test/{n}", "dataset": "mmlupro"} for n in ids]
    repo, revision, _, _ = study.HF_DATA["mmlupro"]
    meta = {"ids": ids, "cohort": "test", "selection_sha256": sha(study.COHORT), "content_sha256": digest(items),
            "source": {"repo": repo, "revision": revision, "sha256": study.SOURCE_SHA["test"]}}
    study.verify_cohort("mmlupro", items, meta)
    with pytest.raises(IntegrityError):
        study.verify_cohort("mmlupro", items, {**meta, "ids": ids[::-1]})


def test_certifies_source_expression_when_operand_is_already_in_the_question():
    item = {**ITEM, "kind": "choice", "question": "Suppose $x=\\sqrt{17}/17$. What is the value of the integral?\n(A) 0.682\n(B) 0.757"}
    assert policy.certificate(item, "An intermediate integral is 1 - x.") is None
    assert policy.certificate(item, "Perhaps the original expression is 1 - x.") is None
    text = "The original expression is (2/π) * I = 1 - x."
    proof = policy.certificate(item, text)
    assert proof["kind"] == "target_with_question_inputs" and proof["derived"] == "B"
    assert proof["question_evidence"] == {"x":"Suppose x=sqrt(17)/17"}
    assert policy.packet(item, text, text, "ready", proof)[0] == text
    assert policy.certificate({**item, "question": item["question"].replace("x=", "y=")}, text) is None


@pytest.mark.parametrize("quantity,rate_unit", [("kWh", "kWh"), ("kilowatt-hours","kilowatt-hour")])
def test_cost_continuation_stops_before_a_numeric_answer(quantity, rate_unit):
    item = {**ITEM, "kind": "choice", "question": "Electricity is 5 cents per kilowatt-hour. What does it cost to run a motor?\n(A) 3 cents\n(B) 6 cents"}
    text = "Energy usage times the price per unit gives the total cost. That would be 1.2 " + quantity + " * 5 cents/" + rate_unit + "."
    proof = policy.certificate(item, text)
    assert proof["kind"] == "total_cost_with_matching_units" and proof["derived"] == "B"
    assert policy.packet(item, text, text, "ready", proof)[0] == text
    for wrong in (text.replace("total cost", "loss per unit"), text.replace("5 cents", "4 cents"),
                  text.replace("cents/" + rate_unit, "cents/mile")):
        assert policy.certificate(item, wrong) is None
