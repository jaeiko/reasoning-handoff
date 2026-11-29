"""The FG arm must consume the same packet, keep failures, and charge both models."""
import copy
import json

import pytest

from handoff import finishable_audit as audit, finishable_study as study
from handoff import finishable as policy, verified_handoff as v
from handoff.backend import MockBackend, MockTokenizer
from handoff.core import MODELS, atomic_json, digest, question_prompt, read_json


ITEM = {"id": "aime2025/test/0", "dataset": "aime2025", "kind": "integer", "answer": "0",
        "question": r"Let $a$, $b$, and $c$ be integers where $a$, $b$, and $c$ are positive integers. Find $a+b+c$."}
CONFIG = {"models": list(study.MODELS_USED), "devices": {"qwen3_4b": "cuda:0", "qwen3_8b": "cuda:1"},
          "dtype": "bfloat16", "seeds": [17, 29, 43], "sampling": {"temperature": 0.6},
          "answer_tokens": 64, "prefill_chunk_size": 1024}


def fixture_run(tmp_path, monkeypatch, *, packet=True):
    cases = study.schedule({"aime2025": [ITEM]}, [17], receiver_free_generation=True)
    plan = {"fingerprint": "test", "config": CONFIG, "cases": cases,
            "receiver_free_generation": True, "previously_observed_in_source_run_or_replay": []}
    monkeypatch.setattr(audit, "verify", lambda _: (plan, {ITEM["id"]: ITEM}))
    journal = study.ctl.Journal(tmp_path, plan, "mock")
    tok = MockTokenizer()
    selected = "a = 15. b = 41. c = 6."
    proof = policy.certificate(ITEM, selected) if packet else None
    text, disposition = policy.packet(ITEM, selected if packet else "", selected, "ready", proof)
    assert bool(text) is packet
    for model in study.MODELS_USED:
        donor = study.condition(ITEM, 17, "donor", model, model)
        journal.start(donor)
        journal.active["stages"] = [{"name": "donor_thought", "request_seconds": None,
                                     "generation": {"input_tokens": 11, "output_tokens": 13}}]
        journal.finish("completed", donor_thought={"text": selected},
                       selected_prefix=selected if packet else "", certificate=proof,
                       transferred_text=text, stage_disposition=disposition,
                       handoff_verification={"reason": "ready"})
    models = {key: MockBackend(MODELS[key]) for key in study.MODELS_USED}
    return journal, models, cases, tok


def fg_case(cases, kind="cross_fg"):
    return next(c for c in cases if c["kind"] == kind)


def replace_record(journal, row):
    body = {k: val for k, val in row.items() if k != "record_digest"}
    atomic_json(journal.path / "records" / (digest(row["condition"]) + ".json"),
                {**body, "record_digest": digest(body)})


def test_opt_in_keeps_every_legacy_case_and_uses_both_directions_and_same_donor():
    old = study.schedule({"aime2025": [ITEM]}, [17, 29, 43])
    new = study.schedule({"aime2025": [ITEM]}, [17, 29, 43], receiver_free_generation=True)
    assert [c for c in new if c["kind"] not in study.FREE_GENERATION_KINDS] == old
    assert len(old) == 42 and len(new) == 54 == len({digest(c) for c in new})
    for c in new:
        if c["kind"] not in study.FREE_GENERATION_KINDS:
            continue
        legacy = {**c, "kind": "cross" if c["kind"] == "cross_fg" else "self_early"}
        assert legacy in old
        assert (c["provider"] == c["receiver"]) is (c["kind"] == "self_fg")
        donor = study.condition(ITEM, c["seed"], "donor", c["provider"], c["provider"])
        assert new.index(donor) < new.index(c)


@pytest.mark.parametrize("kind", ["cross_fg", "self_fg"])
def test_open_thought_same_packet_natural_end_and_full_source_cost(tmp_path, monkeypatch, kind):
    journal, models, cases, tok = fixture_run(tmp_path, monkeypatch)
    monkeypatch.setattr(study, "visible_trial", lambda *a: pytest.fail("FG entered the OFF path"))
    c = fg_case(cases, kind)
    row = study.one(journal, c, ITEM, models, CONFIG)
    source = journal.get(study.condition(ITEM, 17, "donor", c["provider"], c["provider"]))
    assert row["status"] == "completed" and row["evaluation"]["correct"]
    assert row["transferred_text"] == source["transferred_text"]
    stage, = row["stages"]
    assert stage["name"] == "receiver_solve"
    assert stage["prompt"].endswith("<think>\n" + source["transferred_text"] + "\n")
    assert study.ctl.STOP_INSTRUCTION not in stage["prompt"] and "Calculation: " not in stage["prompt"]
    assert stage["generation"]["answer_constraint"]["activation"] == "after_think"
    assert row["receiver_thought"]["natural_close"]
    assert stage["input_tokens"] + stage["budget"] == stage["context_limit"]
    assert stage["thinking_budget"] + len(tok.encode(MODELS[c["receiver"]].closing)) + CONFIG["answer_tokens"] == stage["budget"]
    for field in ("input_tokens", "output_tokens"):
        assert row["cost"][field] == source["cost"][field] + stage["generation"][field]
    assert row["cost"]["offline_source_charged_in_full"]
    assert audit.audit(tmp_path)["free_generation"]["saved"] == 1


def test_rejected_packet_is_scored_as_no_hint_fallback(tmp_path, monkeypatch):
    journal, models, cases, _ = fixture_run(tmp_path, monkeypatch, packet=False)
    c = fg_case(cases)
    row = study.one(journal, c, ITEM, models, CONFIG)
    assert row["transferred_text"] == "" and row["used_no_hint_fallback"]
    assert row["stages"][0]["prompt"].endswith("<think>\n")
    assert row["status"] == "completed" and row["evaluation"]["correct"]
    summary = audit.audit(tmp_path)
    assert summary["all"]["aime2025/qwen3_8b/cross_fg"]["no_hint_fallback"] == 1


def test_context_cap_is_a_failure_even_when_raw_answer_is_correct(tmp_path, monkeypatch):
    journal, models, cases, tok = fixture_run(tmp_path, monkeypatch)
    c = fg_case(cases)
    packet = journal.get(study.condition(ITEM, 17, "donor", c["provider"], c["provider"]))["transferred_text"]
    prompt = study.ctl.think_prompt(tok, MODELS[c["receiver"]], question_prompt(ITEM, 3), packet)
    limit = len(tok.encode(prompt)) + len(tok.encode(MODELS[c["receiver"]].closing)) + CONFIG["answer_tokens"] + 4
    monkeypatch.setattr(study.ctl, "context_limit", lambda _: limit)
    row = study.one(journal, c, ITEM, models, CONFIG)
    assert row["answer_evaluation"]["correct"] is True
    assert row["status"] == "quality_failure" and row["evaluation"]["correct"] is False
    assert "receiver:context_limit" in row["quality_flags"]
    assert not row["receiver_thought"]["natural_close"]
    summary = audit.audit(tmp_path)["all"]["aime2025/qwen3_8b/cross_fg"]
    assert summary["n"] == summary["failed"] == summary["context_limit_failures"] == 1
    row["quality_flags"].remove("receiver:context_limit")
    replace_record(journal, row)
    with pytest.raises(study.ctl.IntegrityError, match="failure flag"):
        audit.audit(tmp_path)


def test_zero_added_thought_is_allowed_after_a_packet(tmp_path, monkeypatch):
    journal, models, cases, tok = fixture_run(tmp_path, monkeypatch)
    generate = MockBackend.generate
    def close_immediately(self, *args, **kwargs):
        out = generate(self, *args, **kwargs)
        raw = self.spec.closing + "<answer>0</answer>"
        out.update(ids=tok.encode(raw), output_tokens=len(tok.encode(raw)), raw_text=raw, text=raw)
        out["bounded_thinking"].update(trace_tokens=0)
        return out
    monkeypatch.setattr(MockBackend, "generate", close_immediately)
    row = study.one(journal, fg_case(cases), ITEM, models, CONFIG)
    assert row["status"] == "completed"
    assert "receiver:zero_additional_thought" in row["observations"]
    assert row["receiver_thought"]["ids"] == []
    audit.audit(tmp_path)


def test_no_context_room_retains_source_cost_without_starting_receiver(tmp_path, monkeypatch):
    journal, models, cases, _ = fixture_run(tmp_path, monkeypatch)
    monkeypatch.setattr(study.ctl, "context_limit", lambda _: 1)
    monkeypatch.setattr(MockBackend, "generate", lambda *a, **kw: pytest.fail("No room for a receiver request"))
    row = study.one(journal, fg_case(cases), ITEM, models, CONFIG)
    assert row["status"] == "unavailable" and row["stages"] == []
    assert row["cost"]["input_tokens"] == 11 and row["cost"]["output_tokens"] == 13
    summary = audit.audit(tmp_path)["all"]["aime2025/qwen3_8b/cross_fg"]
    assert summary["failed"] == summary["context_unavailable"] == 1
    row.pop("source_reference")
    row.pop("source_cost")
    row["cost"] = study.ctl.costs(row)
    replace_record(journal, row)
    with pytest.raises(study.ctl.IntegrityError, match="donor"):
        audit.audit(tmp_path)


def test_changing_gold_changes_only_grading_not_prompt_or_grammar(tmp_path, monkeypatch):
    first, models, cases, _ = fixture_run(tmp_path / "first", monkeypatch)
    second, other_models, _, _ = fixture_run(tmp_path / "second", monkeypatch)
    c = fg_case(cases)
    a = study.one(first, c, ITEM, models, CONFIG)
    b = study.one(second, c, {**ITEM, "answer": "999"}, other_models, CONFIG)
    assert a["stages"][0]["prompt"] == b["stages"][0]["prompt"]
    assert a["stages"][0]["generation"]["answer_constraint"] == b["stages"][0]["generation"]["answer_constraint"]
    assert a["evaluation"]["correct"] is True and b["evaluation"]["correct"] is False


@pytest.mark.parametrize("change", ["prompt", "grammar", "budget", "trace", "cost", "grade", "source"])
def test_audit_rejects_rehashed_tampering(tmp_path, monkeypatch, change):
    journal, models, cases, _ = fixture_run(tmp_path, monkeypatch)
    row = study.one(journal, fg_case(cases), ITEM, models, CONFIG)
    stage = row["stages"][0]
    if change == "prompt":
        stage["prompt"] += "\n</think>\n\n"
        stage["prompt_digest"] = digest(stage["prompt"])
    elif change == "grammar":
        stage["generation"]["answer_constraint"]["activation"] = "immediate"
    elif change == "budget":
        stage["thinking_budget"] -= 1
    elif change == "trace":
        row["receiver_thought"]["ids"] = []
    elif change == "cost":
        row["cost"]["output_tokens"] -= 1
    elif change == "grade":
        row["evaluation"]["correct"] = False
    else:
        row.pop("source_reference")
        row["cost"] = study.ctl.costs(row)
    replace_record(journal, row)
    with pytest.raises(study.ctl.IntegrityError):
        audit.audit(tmp_path)


def test_resume_does_not_overwrite_fg_record_and_counts_missing_donor_failure(tmp_path, monkeypatch):
    journal, models, cases, _ = fixture_run(tmp_path, monkeypatch)
    c = fg_case(cases)
    row = study.one(journal, c, ITEM, models, CONFIG)
    with pytest.raises(study.ctl.IntegrityError):
        study.one(journal, c, ITEM, models, CONFIG)
    assert journal.get(c) == row
    missing = next(x for x in cases if x["kind"] == "cross_fg" and x["provider"] != c["provider"])
    source = study.condition(ITEM, 17, "donor", missing["provider"], missing["provider"])
    (journal.path / "records" / (digest(source) + ".json")).unlink()
    failed = study.one(journal, missing, ITEM, models, CONFIG)
    assert failed["status"] == "unavailable" and failed["evaluation"]["correct"] is False
    assert audit.audit(tmp_path)["all"]["aime2025/qwen3_4b/cross_fg"]["failed"] == 1


@pytest.mark.parametrize("packet", [True, False])
def test_paired_reports_preserve_off_full_and_self_controls(tmp_path, monkeypatch, packet):
    from handoff.contracts import answer_domain
    from handoff.core import evaluate_output
    journal, models, cases, _ = fixture_run(tmp_path, monkeypatch, packet=packet)
    def visible_generate(model, prompt, item, seed, config, **limits):
        output = model.generate(prompt, 160, seed, config["sampling"], answer_domain=answer_domain(item))
        return output, evaluate_output(output, item, True, True), None
    monkeypatch.setattr(study.visible_finish, "generate", visible_generate)
    for c in cases:
        if c["kind"] in {"cross", "self_early", "full", *study.FREE_GENERATION_KINDS}:
            study.one(journal, c, ITEM, models, CONFIG)
    summary = audit.audit(tmp_path)["free_generation"]
    assert summary["planned"] == summary["saved"] == 4
    assert len(summary["matched_all_attempts"]) == 10
    assert len(summary["matched_delivered"]) == (10 if packet else 0)
    for arms in summary["matched_all_attempts"].values():
        assert arms["free_generation"]["n"] == arms["comparison"]["n"] == 1
        assert arms["free_generation"]["natural_close"] == 1


def previous_inputs(tmp_path, monkeypatch):
    previous = tmp_path / "previous"
    monkeypatch.setattr(v, "DATASETS", {"aime2025": 1})
    monkeypatch.setattr(study, "verify_cohort", lambda *args: None)
    for model in study.MODELS_USED:
        origin = previous / model / "aime2025-context"
        config = {**copy.deepcopy(CONFIG), "stage_provider": model, "online_datasets": ["aime2025"],
                  "stage_protocol": v.PROTOCOL}
        files = {}
        for suffix, text in ((".jsonl", json.dumps(ITEM) + "\n"),
                             (".jsonl.meta.json", json.dumps({"content_sha256": digest([ITEM])}))):
            path = origin / "inputs" / ("aime2025" + suffix)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text)
            files["inputs/" + path.name] = study.ctl.sha(path)
        old = {"config_digest": digest(config), "files": files, "cases": []}
        atomic_json(origin / "protocol.json", {**old, "fingerprint": digest(old)})
        atomic_json(origin / "config.json", config)
    return previous


def test_prepare_freezes_opt_in_and_verify_rejects_schedule_mode_drift(tmp_path, monkeypatch):
    previous = previous_inputs(tmp_path, monkeypatch)
    directory = tmp_path / "fg"
    plan = study.prepare(previous, directory, receiver_free_generation=True)
    assert len(plan["cases"]) == 54 and plan["receiver_free_generation"] is True
    assert study.verify(directory)[0] == plan
    plan["receiver_free_generation"] = False
    plan["fingerprint"] = digest({k: val for k, val in plan.items() if k != "fingerprint"})
    atomic_json(directory / "protocol.json", plan)
    with pytest.raises(study.ctl.IntegrityError, match="schedule"):
        study.verify(directory)
    with pytest.raises(FileExistsError):
        study.prepare(previous, directory, receiver_free_generation=True)


def test_reuse_pins_original_packets_costs_and_snapshot_of_completed_records(tmp_path, monkeypatch):
    previous = previous_inputs(tmp_path, monkeypatch)
    parent = tmp_path / "parent"
    old = study.prepare(previous, parent)
    old.update(commit=study.FREE_GENERATION_REFERENCE_RELEASE[0], code_digest=study.FREE_GENERATION_REFERENCE_RELEASE[1])
    old["fingerprint"] = digest({k: val for k, val in old.items() if k != "fingerprint"})
    atomic_json(parent / "protocol.json", old)
    atomic_json(parent / "environment.json", {})
    for model in study.MODELS_USED:
        atomic_json(parent / "environment" / (model + ".json"), {})
    j = study.ctl.Journal(parent, old, "transformers")
    donor, cross = old["cases"][:2]
    public = policy.public_item(ITEM)
    prefix = "a = 15. b = 41. c = 6."
    proof = policy.certificate(public, prefix)
    text, disposition = policy.packet(public, prefix, prefix, "ready", proof)
    assert text
    j.start(donor)
    src = j.finish("completed", transferred_text=text, stage_disposition=disposition, selected_prefix=prefix,
                   certificate=proof, donor_thought={"text": prefix}, handoff_verification={"reason": "ready", "wall_seconds": 0.0},
                   posthoc_exposure=False)
    j.start(cross)
    study.attach_source(j, src)
    measured = j.finish("completed", transferred_text=text, posthoc_exposure=False)
    child = tmp_path / "child"
    plan = study.prepare(previous, child, parent, receiver_free_generation=True)
    assert len(plan["measurement_reference"]["records"]) == 2
    dest = study.ctl.Journal(child, plan, "transformers")
    for c in plan["cases"]:
        study.reuse_measurement(dest, c)
    assert dest.get(cross)["cost"] == measured["cost"]
    assert dest.get(cross)["source_reference"]["record_digest"] == dest.get(donor)["record_digest"]
    assert all(dest.get(c) is None for c in plan["cases"] if c["kind"] in study.FREE_GENERATION_KINDS)
    # Adding a later result to an active parent does not alter the frozen child snapshot.
    j.start(old["cases"][2])
    j.finish("unavailable")
    assert len(read_json(child / "protocol.json")["measurement_reference"]["records"]) == 2
    atomic_json(parent / "records" / (digest(donor) + ".json"), {**src, "transferred_text": "changed"})
    with pytest.raises(study.ctl.IntegrityError):
        study.reuse_measurement(dest, donor, check_only=True)


@pytest.mark.parametrize("change", ["release", "config", "cases", "input"])
def test_reuse_rejects_incompatible_release_settings_schedule_or_inputs(tmp_path, monkeypatch, change):
    previous = previous_inputs(tmp_path, monkeypatch)
    parent = tmp_path / "parent"
    old = study.prepare(previous, parent)
    old.update(commit=study.FREE_GENERATION_REFERENCE_RELEASE[0], code_digest=study.FREE_GENERATION_REFERENCE_RELEASE[1])
    if change == "release":
        old["commit"] = "unknown-source"
    elif change == "config":
        old["config"]["sampling"]["temperature"] = 0.7
    elif change == "cases":
        old["cases"] = old["cases"][1:]
    else:
        (parent / "inputs" / "aime2025.jsonl").write_text("changed\n")
    old["fingerprint"] = digest({k: val for k, val in old.items() if k != "fingerprint"})
    atomic_json(parent / "protocol.json", old)
    with pytest.raises(study.ctl.IntegrityError, match="Reference"):
        study.prepare(previous, tmp_path / "child", parent, receiver_free_generation=True)


def test_interrupted_request_with_generated_tokens_remains_auditable_failure(tmp_path, monkeypatch):
    journal, models, cases, _ = fixture_run(tmp_path, monkeypatch)
    request = study.ctl.request
    def interrupt(*args, **kwargs):
        request(*args, **kwargs)
        raise KeyboardInterrupt
    monkeypatch.setattr(study.ctl, "request", interrupt)
    c = fg_case(cases)
    with pytest.raises(KeyboardInterrupt):
        study.one(journal, c, ITEM, models, CONFIG)
    journal.recover()
    row = journal.get(c)
    assert row["status"] == "interrupted" and row["stages"] and not row["cost"]["metrics_complete"]
    assert audit.audit(tmp_path)["all"]["aime2025/qwen3_8b/cross_fg"]["failed"] == 1


def test_bounded_canary_resumes_without_claiming_early_completion(tmp_path, monkeypatch):
    journal, models, cases, _ = fixture_run(tmp_path / "run", monkeypatch)
    monkeypatch.setattr(study, "verify", lambda _: (journal.plan, {ITEM["id"]: ITEM}))
    monkeypatch.setattr(study, "runtime_info", lambda: {})
    monkeypatch.setattr(study, "create_backend", lambda _, spec, *args: models[spec.key])
    issued = []
    def attempt(journal, c, *args):
        issued.append(c)
        journal.start(c)
        return journal.finish("unavailable")
    monkeypatch.setattr(study, "one", attempt)
    study.run(journal.path, limit=2)
    assert len(issued) == 2 and not (journal.path / "complete.json").exists()
    study.run(journal.path)
    assert len(issued) == len(cases) - 2  # Two donor records existed before the canary.
    assert read_json(journal.path / "complete.json")["records"] == len(cases)


@pytest.mark.parametrize("limit", [0, -1, True])
def test_bad_canary_limit_is_rejected_before_model_loading(tmp_path, limit):
    with pytest.raises(ValueError, match="limit"):
        study.run(tmp_path, limit=limit)
