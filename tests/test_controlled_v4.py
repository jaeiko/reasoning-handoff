import dataclasses
import json
import weakref
from pathlib import Path
from types import SimpleNamespace

import pytest

from handoff.backend import MockBackend
from handoff.controlled import (STOP_INSTRUCTION, IntegrityError, Journal, audit, baseline, case, execute, monitor,
                                hardware_probes, long_probe_prompt, plan_cases, prepare, run, summarize,
                                reference_condition, think_prompt, validate, verify)
from handoff.core import MODELS, atomic_json, digest, read_json
from handoff.data import load_items
from handoff.prefix_budget import PrefixIntegrityError
from handoff.transition import matching_transfer, pairs, report, review_template
from handoff.zebra_queue import READY, verify_completed_b


ROOT = Path(__file__).parents[1]
CONFIG = ROOT / "configs/controlled_qwen3_v4.json"
ITEM = load_items(ROOT / "tests/fixtures/synthetic.jsonl")[0]


def setup(tmp_path, monkeypatch, *, config=None):
    cfg = read_json(CONFIG) if config is None else config
    cfg["seeds"] = [17]
    cfg["full_thinking_tokens"] = 512
    atomic_json(tmp_path / "config.json", cfg)
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    for name in ("mmlupro", "aime2025", "zebralogic"):
        item = {**ITEM, "dataset": name, "id": name + "/test/0"}
        if name == "aime2025":
            item.update(kind="integer", answer="1", question="Compute one plus zero.")
        if name == "zebralogic":
            item["puzzle_group_id"] = "puzzle-a"
        path = inputs / (name + ".jsonl")
        path.write_text(json.dumps(item) + "\n")
        atomic_json(str(path) + ".meta.json", {"content_sha256": digest([item])})
    monkeypatch.setattr("handoff.controlled.revision", lambda: "test-pinned-revision")
    directory = tmp_path / "run"
    plan = prepare(inputs, tmp_path / "config.json", directory,
                   counts=dict.fromkeys(("mmlupro", "aime2025", "zebralogic"), 1), purpose="canary")
    return directory, cfg, plan


def test_plan_has_fresh_baselines_answer_only_short_reasoning_matched_solos_and_three_repetitions():
    cfg = read_json(CONFIG)
    items = [{**ITEM, "dataset": name, "id": name + "/0"} for name in ("mmlupro", "aime2025", "zebralogic")]
    plan = plan_cases(cfg, items)
    assert len(plan) == 456  # 3*(32 offline*3 items + 28 online*2 items)
    assert {c["seed"] for c in plan} == {17, 29, 43}
    for c in plan:
        if c["kind"].startswith("offline_"):
            assert plan.index(baseline(next(i for i in items if i["id"] == c["item_id"]), c["seed"], c["provider"])) < plan.index(c)
        if c["kind"] == "online":
            assert any(p["kind"] == "online_solo" and p["receiver"] == c["receiver"]
                       and p["item_id"] == c["item_id"] and p["seed"] == c["seed"]
                       and p["receiver_budget"] == c["donor_budget"] + c["receiver_budget"] for p in plan)


def test_offline_b_only_runs_b_and_explicit_solo_with_full_donor_cost(tmp_path, monkeypatch):
    source, _, _ = setup(tmp_path, monkeypatch)
    directory = tmp_path / "zebra"
    plan = prepare(source / "inputs", source / "config.json", directory, datasets=["zebralogic"],
                   counts={"zebralogic": 1}, purpose="canary", offline_b_only=True)
    assert len(plan["cases"]) == 10
    assert {c["kind"] for c in plan["cases"]} == {"offline_trace", "solo"}
    controls = [c for c in plan["cases"] if c["kind"] == "solo"]
    assert len(controls) == 2 and all(c["receiver_budget"] == "full" for c in controls)
    assert all(c["answer_transition"] == "stop_instruction" and c["receiver_budget"] == 0
               for c in plan["cases"] if c["kind"] == "offline_trace")
    assert all(not g["offline_b"]["complete"] and g["b_minus_solo"]["mean_total_tokens"] is None
               for g in summarize(directory)["b_vs_solo"])
    result = run(directory, "mock")
    assert result["complete"] and result["integrity_ok"] and len(result["b_vs_solo"]) == 8
    assert set(result["stop_instruction_verified_requests_by_receiver"]) == {"qwen3_4b", "qwen3_8b"}
    for group in result["b_vs_solo"]:
        solo, b = group["recipient_solo_full"], group["offline_b"]
        assert solo["planned"] == b["planned"] == 1 and solo["complete"] and b["complete"]
        assert group["b_minus_solo"]["mean_total_tokens"] == b["mean_total_tokens"] - solo["mean_total_tokens"]
        assert group["b_minus_solo"]["mean_request_seconds"] is None
    journal = Journal(directory, plan, "mock")
    for condition in plan["cases"]:
        if condition["kind"] != "offline_trace":
            continue
        row = journal.get(condition)
        if stages := row["stages"]:
            assert stages[-1]["prompt"].endswith(STOP_INSTRUCTION + "\n</think>\n\n")
            for field in ("input_tokens", "output_tokens"):
                assert row["cost"][field] == row["source_cost"][field] + stages[-1]["generation"][field]
    template = tmp_path / "zebra-review.jsonl"
    assert review_template(directory, template)
    entries = [json.loads(line) for line in template.read_text().splitlines()]
    for row in entries:
        row.update(decision="clean", reason="fixture review")
    template.write_text("".join(json.dumps(row) + "\n" for row in entries))
    reviewed = report(directory, template)
    assert reviewed["b_vs_solo_time_origin"] == "same_run"
    assert all(set(g["clean_only"]) == {"stop_instruction", "solo_full"}
               for g in reviewed["groups"] if g["clean_only"])


def test_zebra_queue_requires_both_completed_b_runs_with_prompt_proof(tmp_path):
    atomic_json(tmp_path / "queue-status.json", {"state": READY})
    for dataset, count, planned in (("mmlupro", 70, 2660), ("aime2025", 30, 1140)):
        run_dir = tmp_path / dataset
        plan = {"purpose": "research", "counts": {dataset: count}, "cases": [None] * planned,
                "code_revision": "b-release", "code_digest": "b-hash"}
        plan["fingerprint"] = digest(plan)
        atomic_json(run_dir / "protocol.json", plan)
        atomic_json(run_dir / "execution.json", {"code_revision": "b-release", "code_digest": "b-hash",
                    "protocol": plan["fingerprint"], "environment": {"backend": "transformers"}})
        atomic_json(run_dir / "supervisor_status.json", {"status": "complete", "worker_exit_code": 0})
        atomic_json(run_dir / "audit.json", {"integrity_ok": True, "complete": True, "saved": planned})
        atomic_json(run_dir / "first-pair-verified.json", {"protocol": plan["fingerprint"],
                    "b_origin": "b-release", "code_digest": "b-hash"})
    verify_completed_b(tmp_path, "b-release")
    proof = tmp_path / "aime2025/first-pair-verified.json"
    atomic_json(proof, {**read_json(proof), "b_origin": "wrong-release"})
    with pytest.raises(IntegrityError, match="aime2025"):
        verify_completed_b(tmp_path, "b-release")


@pytest.mark.parametrize("reuse_tag_only", [False, True])
def test_transition_comparison_reuses_controls_and_audits_exact_model_requests(
    tmp_path, monkeypatch, reuse_tag_only
):
    old, _, old_plan = setup(tmp_path, monkeypatch)
    run(old, "mock")
    original_files = {p: p.read_bytes() for p in old.rglob("*") if p.is_file()}
    directory = tmp_path / "comparison"
    plan = prepare(old / "inputs", old / "config.json", directory, counts=old_plan["counts"],
                   purpose="canary", transition_ab=True, reuse_controls=old, reuse_tag_only=reuse_tag_only)
    assert len(plan["cases"]) == 96
    reused_tag_only = 36 if reuse_tag_only else 0
    assert len(plan["control_reference"]["records"]) == 24 + reused_tag_only
    assert plan["control_reference"]["tag_only_rows"] == reused_tag_only
    assert plan["control_reference"]["protocol"] == old_plan["fingerprint"]
    verified = run(directory, "mock")
    assert verified["saved"] == 96 and verified["reused_tag_only"]["rows"] == reused_tag_only
    events = [json.loads(line) for line in (directory / "events.jsonl").read_text().splitlines()]
    started = [e["condition"] for e in events if e["event"] == "case_started"]
    assert sum(c.get("answer_transition") == "tag_only" for c in started) == 36 - reused_tag_only
    assert sum(c.get("answer_transition") == "stop_instruction" for c in started) == 36
    assert all(p.read_bytes() == raw for p, raw in original_files.items())
    modes_by_kind, raw_pairs = set(), []
    old_records = Journal(old, old_plan, "mock")
    for condition, a, b in pairs(plan, Journal(directory, plan, "mock")):
        assert condition["receiver_budget"] == 0 and condition["provider"] != condition["receiver"]
        if reuse_tag_only:
            original = old_records.get(reference_condition(condition))
            assert a["cost"] == original["cost"] and a["stages"] == original["stages"]
            assert plan["control_reference"]["records"][digest(condition)] == original["record_digest"]
        if matching_transfer(a, b) != "matched":
            continue
        modes_by_kind.add((condition["dataset"], condition["kind"]))
        raw_pairs.append((condition, a, b))
        assert a["transferred_text"] == b["transferred_text"] == a["prefix"]["text"]
        assert a["exposure"] == b["exposure"]
        tag_only, stop = a["stages"][-1], b["stages"][-1]
        closing = "\n</think>\n\n"
        tag_body = tag_only["prompt"].removesuffix(closing)
        stop_body = stop["prompt"].removesuffix(closing)
        assert stop_body.startswith(tag_body)
        assert stop_body[len(tag_body):].lstrip("\n") == STOP_INSTRUCTION
        assert stop["prompt"].endswith(closing)
        assert stop["input_tokens"] > tag_only["input_tokens"]
        assert stop["seed"] == tag_only["seed"] and stop["budget"] == tag_only["budget"]
    assert modes_by_kind == {("mmlupro", "offline_trace"), ("mmlupro", "online"),
                             ("aime2025", "offline_trace"), ("aime2025", "online"),
                             ("zebralogic", "offline_trace")}
    template = tmp_path / "reviews.jsonl"
    assert review_template(directory, template) > 0
    entries = [json.loads(line) for line in template.read_text().splitlines()]
    assert all(r["decision"] is None and STOP_INSTRUCTION not in r["transferred_text"] for r in entries)
    unreviewed = report(directory)
    assert all(not g["clean_only"] for g in unreviewed["groups"])
    assert unreviewed["tag_only_vs_stop_instruction_time_origin"] == (
        "tag_only_reference_run;stop_instruction_current_run" if reuse_tag_only else "same_run"
    )
    for row in entries:
        if row["item_id"].startswith("zebralogic"):
            row.update(decision="exposed", reason="fixture: explicit correct option")
        elif row["item_id"].startswith("mmlupro"):
            row.update(decision="clean", reason="fixture: no final option or equivalent answer")
    template.write_text("".join(json.dumps(row) + "\n" for row in entries))
    grouped = report(directory, template)["groups"]
    for group in grouped:
        if group["counts"].get("clean"):
            a, b = (group["clean_only"][mode] for mode in ("tag_only", "stop_instruction"))
            assert a["denominator"] == b["denominator"] == group["counts"]["clean"]
            assert a["mean_request_seconds"] is None and b["mean_request_seconds"] is None
            assert b["mean_input_tokens"] > a["mean_input_tokens"]
        if group["counts"].get("exposed"):
            assert not group["clean_only"]
    _, a, b = next(pair for pair in raw_pairs if pair[0]["kind"] == "online")
    modified = {**b, "donor_thought": {**b["donor_thought"], "ids": b["donor_thought"]["ids"] + [0]}}
    assert matching_transfer(a, modified) == "different_source_trace"
    with pytest.raises(FileExistsError):
        review_template(directory, template)
    entries[0]["gold"] = "not-the-frozen-answer"
    template.write_text("".join(json.dumps(row) + "\n" for row in entries))
    with pytest.raises(IntegrityError, match="검토"):
        report(directory, template)


def test_transition_reference_rejects_mismatched_input_and_missing_controls(tmp_path, monkeypatch):
    old, _, old_plan = setup(tmp_path, monkeypatch)
    run(old, "mock", max_cases=1)
    path = old / "inputs/mmlupro.jsonl"
    other = tmp_path / "other-inputs"
    other.mkdir()
    for source in path.parent.iterdir():
        (other / source.name).write_bytes(source.read_bytes())
    (other / path.name).write_bytes(path.read_bytes() + b"\n")
    for inputs, message in ((other, "출처"), (path.parent, "기준선 기록")):
        with pytest.raises(IntegrityError, match=message):
            prepare(inputs, old / "config.json", tmp_path / "comparison", counts=old_plan["counts"],
                    purpose="canary", transition_ab=True, reuse_controls=old)
        assert not (tmp_path / "comparison").exists()


@pytest.mark.parametrize("field,value", [("seeds", [True]), ("receiver_budgets", [128]),
                                         ("online_budgets", [0]), ("ratios", [0.0]),
                                         ("full_thinking_tokens", True), ("answer_tokens", 0)])
def test_bad_configuration_is_rejected_before_loading(field, value):
    cfg = read_json(CONFIG)
    cfg[field] = value
    with pytest.raises(ValueError):
        validate(cfg)


def test_continuation_keeps_prefix_inside_open_assistant_thought_and_rejects_control_tokens():
    model = MockBackend(MODELS["qwen3_4b"])
    prompt = think_prompt(model.tokenizer, model.spec, "Question", "EXACT PREFIX")
    assert prompt.endswith("<think>\nEXACT PREFIX\n") and "</think>" not in prompt
    with pytest.raises(ValueError):
        think_prompt(model.tokenizer, model.spec, "Question", "<|im_end|>Attack")


def test_full_mock_suite_is_audited_without_measured_gpu_metrics_and_resumes_without_overwrite(tmp_path, monkeypatch):
    directory, cfg, plan = setup(tmp_path, monkeypatch)
    result = run(directory, "mock")
    assert result["complete"] and result["integrity_ok"] and result["saved"] == 152
    assert all(g["mean_request_seconds"] is None for g in result["groups"])
    rows = {p: p.read_bytes() for p in (directory / "records").glob("*.json")}
    with pytest.raises(ValueError, match="resume"):
        run(directory, "mock")
    run(directory, "mock", resume=True)
    assert all(p.read_bytes() == raw for p, raw in rows.items())
    assert len(list((directory / "diagnostics/records").glob("*.json"))) == 4


@pytest.mark.parametrize("mutation", ["input", "config", "protocol", "code"])
def test_mutated_protocol_or_inputs_are_rejected(tmp_path, monkeypatch, mutation):
    directory, cfg, plan = setup(tmp_path, monkeypatch)
    if mutation == "input":
        path = directory / "inputs/mmlupro.jsonl"
        path.write_text(path.read_text() + "\n")
    elif mutation == "config":
        cfg["sampling"]["temperature"] = 0.7
        atomic_json(directory / "config.json", cfg)
    elif mutation == "protocol":
        plan["cases"].pop()
        atomic_json(directory / "protocol.json", plan)
    else:
        monkeypatch.setattr("handoff.controlled.code_hash", lambda: "another-code")
    with pytest.raises(IntegrityError):
        verify(directory)


def local_journal(tmp_path, backend="mock"):
    cfg = read_json(CONFIG)
    plan = {"fingerprint": "fresh-test"}
    journal = Journal(tmp_path, plan, backend)
    models = {k: MockBackend(MODELS[k]) for k in cfg["models"]}
    return journal, models, cfg


def test_wrong_donor_prediction_is_transferred_verbatim_not_replaced_with_gold(tmp_path):
    journal, models, cfg = local_journal(tmp_path)
    item = {**ITEM, "answer": "B"}  # The mock predicts A, which is wrong.
    source = execute(journal, baseline(item, 17, "qwen3_4b"), item, cfg, models)
    assert source["answer_evaluation"]["answer"] == "A" and not source["evaluation"]["correct"]
    row = execute(journal, case(item, 17, "offline_answer", "qwen3_8b", 128, "qwen3_4b"), item, cfg, models)
    assert row["predicted_answer_transferred"] == "A"
    assert row["transferred_text"] == "Previous model's predicted answer: A."
    assert all(row["transferred_text"] in s["prompt"] for s in row["stages"])
    assert row["cost"]["output_tokens"] == source["cost"]["output_tokens"] + sum(s["generation"]["output_tokens"] for s in row["stages"])


@pytest.mark.parametrize("mode", ["empty", "unfinished", "invalid_answer"])
def test_source_quality_failures_are_preserved_and_not_retried(tmp_path, mode):
    journal, models, cfg = local_journal(tmp_path)
    class Faulty(MockBackend):
        def generate(self, prompt, budget, *args, **kwargs):
            output = super().generate(prompt, budget, *args, **kwargs)
            if kwargs.get("thinking_budget"):
                limit = kwargs["thinking_budget"]
                text = "</think><answer>A</answer>" if mode == "empty" else "R" * limit + "</think><answer>A</answer>" if mode == "unfinished" else "Reasoning.</think>invalid answer"
                n = 0 if mode == "empty" else limit if mode == "unfinished" else len(self.tokenizer.encode("Reasoning."))
                output["bounded_thinking"] = {"limit": limit, "forced_close": mode == "unfinished", "trace_tokens": n,
                                              "termination": "budget" if mode == "unfinished" else "natural"}
            else:
                text = "invalid answer" if mode == "invalid_answer" else output["raw_text"]
            ids = self.tokenizer.encode(text)
            output.update(ids=ids, raw_text=text, text=text, output_tokens=len(ids),
                          finish_reason="length" if mode == "unfinished" and kwargs.get("stop_think") else "stop")
            return output
    models["qwen3_4b"] = Faulty(MODELS["qwen3_4b"])
    source = execute(journal, baseline(ITEM, 17, "qwen3_4b"), ITEM, cfg, models)
    assert source["status"] == "quality_failure" and source["evaluation"]["correct"] is False
    c = case(ITEM, 17, "offline_trace", "qwen3_8b", 0, "qwen3_4b", 0.5)
    row = execute(journal, c, ITEM, cfg, models)
    if mode != "invalid_answer":
        assert row["status"] == "unavailable" and row["evaluation"]["correct"] is False
        assert row["cost"]["output_tokens"] == source["cost"]["output_tokens"]
    else:
        a = execute(journal, case(ITEM, 17, "offline_answer", "qwen3_8b", 0, "qwen3_4b"), ITEM, cfg, models)
        assert a["status"] == "unavailable"


def test_fixed_budget_is_not_silently_reduced_to_fit_context(tmp_path):
    journal, models, cfg = local_journal(tmp_path)
    models["qwen3_4b"].model = SimpleNamespace(config=SimpleNamespace(max_position_embeddings=400))
    row = execute(journal, case(ITEM, 17, "solo", "qwen3_4b", 512), ITEM, cfg, models)
    assert row["status"] == "unavailable" and not row["stages"]
    assert row["error"]["type"] == "ContextBudgetError"


def test_oom_preserves_partial_stage_and_stops_instead_of_retrying(tmp_path):
    journal, models, cfg = local_journal(tmp_path)
    class OOM(MockBackend):
        calls = 0
        def generate(self, *args, **kwargs):
            self.calls += 1
            raise RuntimeError("CUDA out of memory")
    model = models["qwen3_4b"] = OOM(MODELS["qwen3_4b"])
    condition = case(ITEM, 17, "solo", "qwen3_4b", 128)
    with pytest.raises(RuntimeError, match="out of memory"):
        execute(journal, condition, ITEM, cfg, models)
    row = journal.get(condition)
    assert row["status"] == "runtime_failure" and row["pending_stage"]["prompt"]
    assert not row["cost"]["metrics_complete"] and model.calls == 1


def test_unclean_interruption_becomes_failure_and_completed_records_are_immutable(tmp_path):
    journal, models, cfg = local_journal(tmp_path)
    condition = case(ITEM, 17, "solo", "qwen3_4b", 128)
    journal.plan["cases"] = [condition]
    journal.start(condition)
    journal.active["pending_stage"] = {"name": "receiver_thought"}
    journal.checkpoint()
    journal.active = None
    journal.recover()
    row = journal.get(condition)
    assert row["status"] == "interrupted" and not row["cost"]["metrics_complete"]
    with pytest.raises(IntegrityError, match="덮어"):
        journal.start(condition)


def test_record_tampering_and_wrong_source_seed_are_rejected(tmp_path):
    journal, models, cfg = local_journal(tmp_path)
    c = baseline(ITEM, 17, "qwen3_4b")
    execute(journal, c, ITEM, cfg, models)
    path = tmp_path / "records" / (digest(c) + ".json")
    row = read_json(path)
    row["evaluation"]["correct"] = not row["evaluation"]["correct"]
    atomic_json(path, row)
    with pytest.raises(IntegrityError):
        journal.get(c)
    with pytest.raises(IntegrityError, match="기준선"):
        execute(journal, case(ITEM, 29, "offline_trace", "qwen3_8b", 0, "qwen3_4b", 0.5), ITEM, cfg, models)


def test_incomplete_groups_do_not_publish_accuracy_or_cost_as_final_results(tmp_path, monkeypatch):
    directory, cfg, plan = setup(tmp_path, monkeypatch)
    run(directory, "mock", max_cases=1)
    result = summarize(directory)
    assert not result["complete"] and result["saved"] == 1
    assert all(g["answer_accuracy"] is None and g["pipeline_success_rate"] is None and g["mean_total_tokens"] is None
               for g in result["groups"] if not g["complete"])
    assert audit(directory)["integrity_ok"]


def test_long_prefill_probe_and_prefix_probe_are_excluded_from_research_plan(tmp_path):
    journal, models, cfg = local_journal(tmp_path)
    hardware_probes(tmp_path, journal.plan, cfg, models, "mock")
    records = [read_json(p) for p in (tmp_path / "diagnostics/records").glob("*.json")]
    assert len(records) == 4 and all(r["diagnostic_only"] for r in records)
    for row in records:
        if row["condition"]["kind"] == "near_context_prefill_probe":
            assert row["stages"][0]["input_tokens"] >= 0.9 * 40960


def test_repaired_actual_questions_are_sent_to_both_models_only_as_diagnostics(tmp_path):
    journal, models, cfg = local_journal(tmp_path)
    items = [{"id": f"aime2025/test/{n}", "dataset": "aime2025", "kind": "integer",
              "question": r"Compute $\\frac{1}{2}+\\frac{1}{2}$.", "answer": "999"}
             for n in (18, 19, 27)]
    hardware_probes(tmp_path, journal.plan, cfg, models, "mock", items)
    records = [read_json(p) for p in (tmp_path / "diagnostics/records").glob("*.json")]
    assert len(records) == 10 and all(row["diagnostic_only"] for row in records)
    actual = [r for r in records if r["condition"]["kind"] == "repaired_input_probe"]
    assert len(actual) == 6 and not list((tmp_path / "records").glob("*.json"))
    for row in actual:
        item = next(i for i in items if i["id"] == row["condition"]["item_id"])
        assert row["input_question_digest"] == digest(item["question"])
        assert all(item["question"] in stage["prompt"] for stage in row["stages"])
        assert row["status"] == "completed"  # A wrong prediction is not an input defect.


def test_broken_actual_input_blocks_research_and_diagnostics_never_overwrite(tmp_path):
    journal, models, cfg = local_journal(tmp_path)
    item = {"id": "aime2025/test/18", "dataset": "aime2025", "kind": "integer",
            "question": "Broken \x0crac{1}{2}", "answer": "1"}
    with pytest.raises(IntegrityError, match="제어 문자"):
        hardware_probes(tmp_path, journal.plan, cfg, models, "mock", [item])
    before = {p: p.read_bytes() for p in (tmp_path / "diagnostics/records").glob("*.json")}
    assert len(before) == 4 and not list((tmp_path / "records").glob("*.json"))
    with pytest.raises(IntegrityError, match="제어 문자"):
        hardware_probes(tmp_path, journal.plan, cfg, models, "mock", [item])
    assert all(p.read_bytes() == content for p, content in before.items())


def test_registered_model_revisions_are_part_of_execution_identity():
    for key in read_json(CONFIG)["models"]:
        spec = dataclasses.asdict(MODELS[key])
        assert len(spec["revision"]) == 40 and spec["parameters"] <= 9_000_000_000


def test_gold_and_solution_metadata_cannot_change_any_generation_prompt(tmp_path):
    cfg = read_json(CONFIG)
    def solve_with(item, directory):
        journal, models, _ = local_journal(directory)
        row = execute(journal, baseline(item, 17, "qwen3_4b"), item, cfg, models)
        return [s["prompt"] for s in row["stages"]]
    a = solve_with({**ITEM, "solution": "SECRET_SOLUTION"}, tmp_path / "a")
    b = solve_with({**ITEM, "answer": "B", "solution": "DIFFERENT_SECRET"}, tmp_path / "b")
    assert a == b and all("SECRET" not in p for p in a)


def test_watchdog_stops_only_its_child_after_stalled_stage_and_does_not_retry(tmp_path, monkeypatch):
    clock = [0.0]
    monkeypatch.setattr("handoff.controlled.time.monotonic", lambda: clock[0])
    monkeypatch.setattr("handoff.controlled.time.sleep", lambda interval: clock.__setitem__(0, clock[0] + interval))
    class Child:
        stopped = 0
        def poll(self):
            return None
        def terminate(self):
            self.stopped += 1
        def wait(self, timeout=None):
            return 0
    child = Child()
    with pytest.raises(TimeoutError):
        monitor(child, tmp_path, timeout=3, interval=1, grace=0)
    assert child.stopped == 1


def test_audit_regrades_raw_output_even_if_a_changed_grade_has_a_new_digest(tmp_path, monkeypatch):
    directory, cfg, plan = setup(tmp_path, monkeypatch)
    run(directory, "mock", max_cases=1)
    path = next((directory / "records").glob("*.json"))
    row = read_json(path)
    row["answer_evaluation"]["correct"] = not row["answer_evaluation"]["correct"]
    row.pop("record_digest")
    row["record_digest"] = digest(row)
    atomic_json(path, row)
    result = audit(directory)
    assert not result["integrity_ok"] and "independent_grading" in {e[1] for e in result["errors"]}


@pytest.mark.parametrize("returned", [False, True])
def test_prefix_cap_regression_stops_before_any_receiver_request(tmp_path, monkeypatch, returned):
    journal, models, cfg = local_journal(tmp_path)
    execute(journal, baseline(ITEM, 17, "qwen3_4b"), ITEM, cfg, models)
    from handoff.core import cut_trace as cut
    def invalid_cut(ids, tokenizer, ratio, boundary):
        if not returned:
            raise PrefixIntegrityError("부분 풀이가 요청 토큰 상한을 넘었습니다")
        return cut(ids, tokenizer, 1.0, boundary)
    monkeypatch.setattr("handoff.controlled.cut_trace", invalid_cut)
    c = case(ITEM, 17, "offline_trace", "qwen3_8b", 0, "qwen3_4b", 0.25)
    with pytest.raises(IntegrityError):
        execute(journal, c, ITEM, cfg, models)
    assert journal.get(c)["status"] == "runtime_failure" and not journal.get(c)["stages"]


def test_completed_record_is_not_overwritten_when_trailing_event_write_fails(tmp_path, monkeypatch):
    journal, models, cfg = local_journal(tmp_path)
    original = journal.event
    def event(name, **fields):
        if name == "case_saved":
            raise OSError("event storage unavailable")
        original(name, **fields)
    monkeypatch.setattr(journal, "event", event)
    c = case(ITEM, 17, "solo", "qwen3_4b", 0)
    with pytest.raises(OSError, match="event storage"):
        execute(journal, c, ITEM, cfg, models)
    assert journal.get(c)["status"] == "completed" and journal.active is None


def test_long_probe_calibrates_repeated_bpe_counts_instead_of_multiplying_isolated_counts():
    from handoff.backend import MockTokenizer
    class MergingTokenizer(MockTokenizer):
        def encode(self, text, add_special_tokens=False):
            # The isolated unit is eight tokens; adjacent repeated units merge
            # to seven each. This reproduces the real Qwen preflight failure.
            unit = "A condition constrains another condition. "
            if text == unit:
                return [0] * 8
            n = text.count(unit)
            return [0] * (100 + n * 7)
    tok = MergingTokenizer()
    prompt = long_probe_prompt(tok, MODELS["qwen3_4b"], ITEM, 40960, 64)
    assert 0.9 * 40960 <= len(tok.encode(prompt)) <= 40960 - 64 - 32


def test_zero_additional_receiver_thought_is_an_observation_not_an_empty_source_failure(tmp_path):
    journal, models, cfg = local_journal(tmp_path)
    execute(journal, baseline(ITEM, 17, "qwen3_4b"), ITEM, cfg, models)
    class Immediate(MockBackend):
        def generate(self, prompt, budget, *args, **kwargs):
            output = super().generate(prompt, budget, *args, **kwargs)
            text = "</think><answer>A</answer>"
            ids = self.tokenizer.encode(text)
            output.update(ids=ids, text=text, raw_text=text, output_tokens=len(ids), finish_reason="answer_closed",
                          bounded_thinking={"limit": kwargs["thinking_budget"], "forced_close": False,
                                            "trace_tokens": 0, "termination": "natural"})
            return output
    models["qwen3_8b"] = Immediate(MODELS["qwen3_8b"])
    c = case(ITEM, 17, "offline_trace", "qwen3_8b", 128, "qwen3_4b", 1.0)
    row = execute(journal, c, ITEM, cfg, models)
    assert row["status"] == "completed" and row["evaluation"]["correct"]
    assert row["receiver_thought"]["ids"] == [] and not row["quality_flags"]
    assert row["observations"] == ["receiver:zero_additional_thought"]


@pytest.mark.parametrize("mode", ["planned_tail", "interior", "natural_tail", "full_tail"])
def test_character_cut_at_planned_token_cap_preserves_raw_ids_answer_and_cost(tmp_path, mode):
    journal, models, cfg = local_journal(tmp_path)
    class SplitCharacter(MockBackend):
        def generate(self, prompt, budget, *args, **kwargs):
            output = super().generate(prompt, budget, *args, **kwargs)
            # Incomplete UTF-8 omega, reproducing the real AIME 128-token case.
            trace_ids = self.tokenizer.encode("Wait, ") + [0xCE]
            if mode == "interior":
                trace_ids += self.tokenizer.encode("X")
            ids = trace_ids + self.tokenizer.encode("</think><answer>A</answer>")
            text = self.tokenizer.decode(ids)
            forced = mode != "natural_tail"
            output.update(ids=ids, raw_text=text, text=text, output_tokens=len(ids),
                          finish_reason="answer_closed", bounded_thinking={
                              "limit": kwargs["thinking_budget"], "forced_close": forced,
                              "trace_tokens": len(trace_ids),
                              "termination": "budget" if forced else "natural"})
            return output
    models["qwen3_4b"] = SplitCharacter(MODELS["qwen3_4b"])
    c = case(ITEM, 17, "solo", "qwen3_4b", "full" if mode == "full_tail" else 128)
    row = execute(journal, c, ITEM, cfg, models)
    assert row["answer_evaluation"]["correct"]
    assert row["receiver_thought"]["ids"][-1] == (ord("X") if mode == "interior" else 0xCE)
    assert row["cost"]["output_tokens"] == len(row["stages"][0]["generation"]["ids"])
    if mode == "planned_tail":
        assert row["status"] == "completed" and row["evaluation"]["correct"]
        assert row["observations"] == ["receiver:planned_utf8_boundary"]
        assert not row["quality_flags"]
    else:
        assert row["status"] == "quality_failure" and not row["evaluation"]["correct"]
        assert "receiver:invalid_utf8_boundary" in row["quality_flags"]


def test_audit_and_summary_release_raw_records_instead_of_retaining_entire_cohort(tmp_path, monkeypatch):
    directory, cfg, plan = setup(tmp_path, monkeypatch)
    run(directory, "mock")
    active = {"current": 0, "peak": 0}
    original = Journal.get
    class Tracked(dict):
        pass
    def released():
        active["current"] -= 1
    def tracked(self, condition):
        value = original(self, condition)
        if value is None:
            return None
        value = Tracked(value)
        active["current"] += 1
        active["peak"] = max(active["peak"], active["current"])
        weakref.finalize(value, released)
        return value
    monkeypatch.setattr(Journal, "get", tracked)
    result = summarize(directory)
    assert result["saved"] == 152 and result["complete"] and result["integrity_ok"]
    assert active["peak"] < 10 and active["current"] == 0
