"""Single-GPU local variant: same frozen policy, one resident model, donors before receivers."""
import json

import pytest

from handoff import finishable_study as study
from handoff.core import atomic_json, digest, read_json


CONFIGS = study.Path(__file__).parents[1] / "configs"
LOCAL = read_json(CONFIGS / "finishable_local_1_7b_4b.json")
PAIR = tuple(LOCAL["models"])


def item(n, dataset="mmlupro"):
    return {"id": f"{dataset}/test/{n}", "dataset": dataset, "kind": "choice", "answer": "A",
            "question": f"Question {n}?\n(A) yes\n(B) no"}


def test_local_configs_and_server_schedule():
    assert PAIR == ("qwen3_1_7b", "qwen3_4b") and LOCAL["weight_quantization"] is None
    study.validate_local(LOCAL)
    int8 = read_json(CONFIGS / "finishable_local_4b_8b_int8.json")
    study.validate_local(int8)
    assert tuple(int8["models"]) == study.MODELS_USED and int8["weight_quantization"] == "int8_weight_only"
    groups = {"mmlupro": [item(0), item(1)]}
    assert study.schedule(groups, [17], receiver_free_generation=True) == study.schedule(
        groups, [17], receiver_free_generation=True, models_used=study.MODELS_USED)
    local = study.schedule(groups, [17], receiver_free_generation=True, models_used=PAIR)
    assert {c["receiver"] for c in local} == set(PAIR)
    assert {c["provider"] for c in local} - {None} == set(PAIR)


def run_fixture(tmp_path, monkeypatch, limit=None):
    items = {i["id"]: i for i in (item(0), item(1))}
    cases = study.schedule({"mmlupro": list(items.values())}, [17], receiver_free_generation=True,
                           models_used=PAIR)
    plan = {"fingerprint": "local-test", "config": LOCAL, "cases": cases, "local_variant": {"label": "t"}}
    journal = study.ctl.Journal(tmp_path, plan, "mock")
    resident, loads = set(), []

    class Model:
        def __init__(self, key):
            assert not resident, "two models resident on one GPU"
            resident.add(key)
            loads.append(key)
            self.key = key

        def close(self):
            resident.discard(self.key)

    def one(journal, c, it, models, config):
        assert models[c["receiver"]].key == c["receiver"] and resident == {c["receiver"]}
        assert study.dependencies_saved(journal, c, it), c
        journal.start(c)
        return journal.finish("completed", evaluation={"correct": True, "output_contract_valid": True})

    monkeypatch.setattr(study, "one", one)
    pool = study.OneResident(Model)
    return journal, plan, items, pool, loads, cases


def test_sequential_runs_every_condition_after_its_donor_with_few_model_loads(tmp_path, monkeypatch):
    journal, plan, items, pool, loads, cases = run_fixture(tmp_path, monkeypatch)
    assert study.run_sequential(journal, plan, items, pool, LOCAL, PAIR, None) is True
    assert all(journal.get(c) for c in cases)
    # One pass per model, plus one return for receivers whose donor came from the second model.
    assert len(loads) <= 3, loads


def test_sequential_limit_leaves_a_resumable_partial_run(tmp_path, monkeypatch):
    journal, plan, items, pool, loads, cases = run_fixture(tmp_path, monkeypatch)
    assert study.run_sequential(journal, plan, items, pool, LOCAL, PAIR, 5) is False
    assert sum(journal.get(c) is not None for c in cases) == 5
    assert study.run_sequential(journal, plan, items, pool, LOCAL, PAIR, None) is True
    assert all(journal.get(c) for c in cases)


def test_prepare_local_freezes_pair_and_reverifies(tmp_path, monkeypatch):
    monkeypatch.setattr(study, "verify_cohort", lambda *a: None)
    monkeypatch.setattr(study.ctl, "revision", lambda: "test-commit")
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    rows = [item(n) for n in range(study.v.DATASETS["mmlupro"])]
    (inputs / "mmlupro.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    atomic_json(inputs / "mmlupro.jsonl.meta.json", {"content_sha256": digest(rows)})
    config = tmp_path / "local.json"
    atomic_json(config, LOCAL)
    plan = study.prepare_local(inputs, config, tmp_path / "run", receiver_free_generation=True)
    assert plan["counts"] == {"mmlupro": 24} and plan["source_protocols"] == {}
    assert plan["local_variant"]["kv_cache_values"] == "bfloat16_unquantized"
    assert plan["local_variant"]["weights"] == "bfloat16"
    assert {c["receiver"] for c in plan["cases"]} == set(PAIR)
    assert {c["kind"] for c in plan["cases"]} >= study.FREE_GENERATION_KINDS
    verified, by_id = study.verify(tmp_path / "run")
    assert verified == plan and len(by_id) == 24


@pytest.mark.parametrize("change", ["second_gpu", "per_model_weights", "kv_quantization", "int4_weights",
                                    "missing_label", "float16", "unknown_pair"])
def test_local_configuration_rejects_unsupported_variants(change):
    config = json.loads(json.dumps(LOCAL))
    if change == "second_gpu":
        config["devices"]["qwen3_4b"] = "cuda:1"
    elif change == "per_model_weights":
        config["weight_quantization"] = {"qwen3_1_7b": None, "qwen3_4b": "int8_weight_only"}
    elif change == "kv_quantization":
        config["kv_cache_dtype"] = "int8"
    elif change == "int4_weights":
        config["weight_quantization"] = "int4_weight_only"
    elif change == "unknown_pair":
        config.update(models=["qwen3_1_7b", "qwen3_8b"], devices=dict.fromkeys(["qwen3_1_7b", "qwen3_8b"], "cuda:0"),
                      kv_cache_gpu_token_limit=dict.fromkeys(["qwen3_1_7b", "qwen3_8b"], None))
    elif change == "missing_label":
        config["preliminary_label"] = ""
    else:
        config["dtype"] = "float16"
    with pytest.raises(ValueError):
        study.validate_local(config)



def test_stop_request_is_a_save_point_and_resume_completes(tmp_path, monkeypatch):
    journal, plan, items, pool, loads, cases = run_fixture(tmp_path / "run", monkeypatch)
    calls = []
    inner = study.one

    def one(journal, c, it, models, config):
        calls.append(c)
        if len(calls) == 3:
            study.request_stop(journal.path)  # Arrives while the third condition is generating.
        return inner(journal, c, it, models, config)

    monkeypatch.setattr(study, "one", one)
    assert study.run_sequential(journal, plan, items, pool, LOCAL, PAIR, None) is False
    saved = [c for c in cases if journal.get(c) is not None]
    assert len(saved) == 3 and all(journal.get(c)["status"] == "completed" for c in saved)
    study.stop_file(journal.path).unlink()
    journal.recover()  # What run does on resume: nothing was left mid-condition, so nothing is interrupted.
    assert [c for c in cases if journal.get(c) is not None] == saved
    assert study.run_sequential(journal, plan, items, pool, LOCAL, PAIR, None) is True
    assert all(journal.get(c)["status"] == "completed" for c in cases)
    assert len(calls) == len(cases)
