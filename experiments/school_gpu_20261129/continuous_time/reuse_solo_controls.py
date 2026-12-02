"""Reuse original single-model controls whose actual request matches the school protocol."""
import argparse
import csv
import json
import math
import os
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace


def publish_if_missing(store, staging, key, raw):
    """Link a fully checked receipt into the live cache without replacing another result."""
    existing = store.read("controls", key)
    if existing is not None:
        return existing
    staging.save("controls", key, raw)
    target = store.path("controls", key)
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(staging.path("controls", key), target)
    except FileExistsError:
        pass
    return store.read("controls", key)


def inspect_control(a, store, staging, item, model, config, budget):
    from archived_fixed_requests import verified_stage

    name = model.spec.key
    condition = a.ctl.case(item, 17, "online_solo" if budget else "solo", name, budget)
    archive = a.base.ARCHIVE / item["dataset"] / "records"
    path = archive / (a.digest(condition) + ".json")
    row = dict(item=item["id"], model=name, budget=budget, state="missing",
               prompt_matches=False, correct=None, generated=None, seconds=None, archive_record=None)
    if not path.is_file():
        return row
    old = a.past.raw_file(path)
    a.require(old["condition"] == condition, "wrong archived control identity")
    row["archive_record"] = old["record_digest"]
    if old["status"] != "completed" or len(old["stages"]) != 1 or old.get("quality_flags"):
        return dict(row, state="incomplete")

    stage = old["stages"][0]
    output = stage["generation"]
    question = a.question_prompt(item, 3)
    if budget:
        prompt = a.ctl.think_prompt(model.tokenizer, model.spec, question, "")
        close = model.tokenizer.encode(model.spec.closing, add_special_tokens=False)
        expected_limit = budget + len(close) + config["answer_tokens"]
    else:
        prompt = a.make_prompt(model.tokenizer, model.spec, question, False, a.ctl.STOP_INSTRUCTION)
        expected_limit = config["answer_tokens"]
    same = (verified_stage(a, stage, name, item, model, config, prompt, "receiver_solve")
            and stage["thinking_budget"] == (budget or None) and stage["budget"] == expected_limit)
    trace = old.get("receiver_thought")
    scoring_input = (dict(output, answer_raw_text=trace["answer_raw_text"], text=trace["answer_text"])
                     if budget else output)
    evaluation = a.ctl.evaluate_output(scoring_input, item, not budget, True)
    a.require(all(evaluation[k] == old["evaluation"][k] for k in ("answer", "correct", "output_contract_valid")),
              "rescoring original answer changed its result")
    seconds = old["observed_wall_seconds"]
    row.update(correct=evaluation["correct"], generated=output["output_tokens"], seconds=seconds,
               prompt_matches=same)
    if not (math.isfinite(seconds) and 0 <= stage["request_seconds"] <= seconds and evaluation["output_contract_valid"]):
        return dict(row, state="invalid_measurement")
    if not same:
        return dict(row, state="different_request")

    key = ("control", item["id"], 17, name, budget)
    if not budget:
        key += ("stop_instruction",)
    raw = dict(status="completed", evaluation=evaluation, answer_evaluation=old.get("answer_evaluation"),
               stages=[stage], flags=[], observations=old.get("observations", []), seconds=seconds,
               additional_trace=trace, archive_record=old["record_digest"],
               cost=a.study.cost(output["input_tokens"], output["output_tokens"], seconds))
    registered = publish_if_missing(store, staging, key, raw)
    a.require(len(registered["stages"]) == 1 and
              verified_stage(a, registered["stages"][0], name, item, model, config, prompt, "receiver_solve") and
              registered["stages"][0]["budget"] == expected_limit and
              registered["stages"][0]["thinking_budget"] == (budget or None),
              "stored native control does not match the verified request")
    status = "imported_original" if registered.get("archive_record") == old["record_digest"] else "existing_measured_control"
    return dict(row, state=status)


def run(root):
    root = root.resolve()
    sys.path.insert(0, str(root / "b-only-1130-v1"))
    import b_only_run
    from transformers import AutoTokenizer

    a, _, _ = b_only_run.bind()
    data, configs, _, signature = a.base.setup()
    folder = root / "protocol-audit-1201-v1"
    store = a.study.Files(a.N, signature)
    models = []
    for name in a.study.MODEL_KEYS:
        spec = a.study.MODELS[name]
        tokenizer = AutoTokenizer.from_pretrained(spec.repo, revision=spec.revision, local_files_only=True,
                                                  trust_remote_code=False)
        models.append(SimpleNamespace(spec=spec, tokenizer=tokenizer))
    with tempfile.TemporaryDirectory(prefix=".control-reuse-", dir=a.N) as temp:
        staging = a.study.Files(Path(temp), signature)
        rows = [inspect_control(a, store, staging, item, model, configs["mmlupro"], budget)
                for item in data["mmlupro"] for model in models for budget in (0, *a.study.CAPS["mmlupro"])]
    report = folder / "mmlupro-solo-reuse.csv"
    with tempfile.NamedTemporaryFile("w", dir=folder, newline="", encoding="utf-8-sig", delete=False) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    Path(handle.name).replace(report)
    return dict(previous_controls=len(rows), same_prompt=sum(r["prompt_matches"] for r in rows),
                registered=sum(r["state"] in {"imported_original", "existing_measured_control"} for r in rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    print(json.dumps(run(parser.parse_args().root)))
