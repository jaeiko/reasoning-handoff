"""Tripwires for the observable research comparisons, independent of CUDA or network."""

import csv
import gzip
import json
from types import SimpleNamespace

import pytest
from handoff import controlled as ctl
from handoff.backend import MockTokenizer
from handoff.core import MODELS
from handoff.fixed_cuts import run
from handoff.fixed_cuts.cohort import CONFIG
from handoff.fixed_cuts.study import MODEL_KEYS, Study

torch = pytest.importorskip("torch")


class Tokenizer(MockTokenizer):
    family = "qwen3"

    def get_vocab(self):
        return {chr(i): i for i in range(127)}


class Driver:
    def __init__(self):
        self.config = SimpleNamespace(max_position_embeddings=40960)

    def generate(self, *, input_ids, output, stopping_criteria, **kw):
        seq = input_ids
        for t in output:
            seq = torch.cat([seq, torch.tensor([[t]])], dim=-1)
            if any(x(seq, None) for x in stopping_criteria):
                break
        return seq


class FixtureModel:
    def __init__(self, key):
        self.spec, self.device, self.tokenizer, self.model, self.torch = (
            MODELS[key],
            "cpu",
            Tokenizer(),
            Driver(),
            torch,
        )

    def generate(
        self,
        prompt,
        max_new_tokens,
        seed,
        sampling,
        *,
        stop_think=False,
        answer_domain=None,
        thinking=False,
        thinking_budget=None,
        **kw,
    ):
        thinking = stop_think or thinking_budget is not None
        trace = "Use the first relation.\n\nCompute the second quantity.\n\nThen add the integers."
        if thinking_budget is not None:
            trace = trace[:thinking_budget]
        prediction = "117"
        if "Role audit" in prompt:
            from handoff.controlled import STOP_INSTRUCTION

            miss = self.spec.key == "qwen3_4b"
            if not thinking and STOP_INSTRUCTION in prompt:
                miss = not miss
            if (answer_domain or {}).get("kind") == "choice":
                prediction = "B" if miss else "A"
            else:
                prediction = "118" if miss else "117"
        response = ((trace + "</think>") if thinking else "") + (
            "" if stop_think else f"<answer>{prediction}</answer>"
        )
        ids = self.tokenizer.encode(prompt)
        out = self.model.generate(
            input_ids=torch.tensor([ids]),
            output=self.tokenizer.encode(response)[:max_new_tokens],
            stopping_criteria=[],
        )
        gen = out[0, len(ids) :].tolist()
        text = self.tokenizer.decode(gen)
        end = (
            "length"
            if len(gen) == max_new_tokens
            else "think_closed"
            if stop_think
            else "answer_closed"
        )
        ans = dict(
            raw_text=text,
            text=text,
            ids=gen,
            input_tokens=len(ids),
            output_tokens=len(gen),
            finish_reason=end,
        )
        if thinking_budget is not None:
            ans["bounded_thinking"] = {
                "limit": thinking_budget,
                "forced_close": False,
                "trace_tokens": len(trace),
                "termination": "natural",
            }
        return ans


@pytest.fixture
def groups():
    return {
        "aime2025": [
            dict(
                dataset="aime2025",
                id="aime2025/fixture/1",
                kind="integer",
                question="Role audit. Find the sum.",
                answer="117",
            )
        ],
        "mmlupro": [
            dict(
                dataset="mmlupro",
                id="mmlupro/fixture/1",
                kind="choice",
                question="Role audit. Choose one.\n(A) One\n(B) Two",
                answer="A",
            )
        ],
    }


def test_same_prefix_both_directions_and_resume(tmp_path, monkeypatch, groups):
    models = {key: FixtureModel(key) for key in MODEL_KEYS}
    study = Study(tmp_path, {ds: CONFIG for ds in groups}, "fixture", models)
    run.measure(study, groups, True)
    run.measure(study, groups, False, compare_off=True)

    def rows(directory):
        with (tmp_path / directory / "paired-results.csv").open(encoding="utf-8-sig") as file:
            return list(csv.DictReader(file))

    on_only = rows("canary-report")
    all_conditions = rows("report-off-on")
    assert len(on_only) == 28 and len(all_conditions) == 84
    assert {
        (r["item"], r["receiver"], r["method"], r["level"], r["row_digest"]) for r in on_only
    } == {
        (r["item"], r["receiver"], r["method"], r["level"], r["row_digest"])
        for r in all_conditions
        if r["arm"] == "on"
    }
    for row in all_conditions:
        assert row["delivered"] == "True"
        assert (row["solo_full_correct"] == "True") == (row["receiver"] == "qwen3_8b")
        assert (row["provider_solo_full_correct"] == "True") == (row["provider"] == "qwen3_8b")
        peers = [
            p
            for p in all_conditions
            if (p["item"], p["receiver"], p["method"], p["level"])
            == (row["item"], row["receiver"], row["method"], row["level"])
        ]
        assert {p["arm"] for p in peers} == set(run.ARMS) and len(
            {p["source_ref"] for p in peers}
        ) == 1
        with gzip.open(tmp_path / "results" / row["raw_file"]) as f:
            r = json.load(f)
        prompt = r["receiver_raw"]["stages"][0]["prompt"]
        assert r["prefix_text"] in prompt and (ctl.STOP_INSTRUCTION in prompt) == (
            r["arm"] == "off_B"
        )
        assert (
            prompt.endswith(r["prefix_text"] + "\n")
            if r["arm"] == "on"
            else prompt.endswith("</think>\n\n")
        )
        assert (
            r["cost_to_boundary"]["total"]
            == r["source_at_boundary"]["total"] + r["receiver_cost"]["total"]
        )
        if r["method"] == "offline":
            assert r["source_at_boundary"]["seconds"] <= r["source_full"]["seconds"]

    def fail_generate(*args, **kwargs):
        pytest.fail("An immutable measured request was sampled again")

    monkeypatch.setattr(FixtureModel, "generate", fail_generate)
    run.measure(study, groups, False, compare_off=True)
    assert rows("report-off-on") == all_conditions


def test_prepared_packet_is_not_a_delivery_if_receiver_cannot_start(tmp_path):
    item = dict(
        dataset="aime2025",
        id="aime2025/fixture/2",
        kind="integer",
        question="Find the sum.",
        answer="117",
    )
    models = {key: FixtureModel(key) for key in MODEL_KEYS}
    models["qwen3_8b"].model.config.max_position_embeddings = 8
    study = Study(tmp_path, {"aime2025": CONFIG}, "fixture", models)
    donor_cost = {"input": 10, "output": 13, "total": 23, "seconds": 1.4}
    row = study.receive(
        "fixed",
        "online",
        item,
        "qwen3_4b",
        8192,
        "on",
        {"text": "51+67-1", "n": 7, "cost": donor_cost},
        donor_cost,
        "source",
        "budget",
    )
    assert row["delivered"] is False and row["status"] == "unavailable"
    assert row["tokens"] == 23 and not row["correct"]


@pytest.mark.parametrize("only_cut, expected_missing", [(None, 12), (8192, 2)])
def test_unavailable_online_cuts_are_visible_with_offline_success(tmp_path, monkeypatch, groups, only_cut, expected_missing):
    models = {key: FixtureModel(key) for key in MODEL_KEYS}
    study = Study(tmp_path, {ds: CONFIG for ds in groups}, "fixture", models)
    thought = ctl.thought

    def no_online_source(*args, **kwargs):
        if args[7] == "donor_thought" and (only_cut is None or args[5] == only_cut):
            raise ctl.Unavailable("natural trace is empty")
        return thought(*args, **kwargs)

    monkeypatch.setattr(ctl, "thought", no_online_source)
    with pytest.raises(RuntimeError, match="유효한 이식 비교가 없는 조건"):
        run.measure(study, groups, True)
    status = json.loads((tmp_path / "canary-report/status.json").read_text())
    assert (status["state"], status["finished"], status["all_attempts_recorded"]) == (
        "incomplete", False, True)
    assert status["rows"] == 28
    online = [g for g in status["coverage"] if g["method"] == "online"]
    offline = [g for g in status["coverage"] if g["method"] == "offline"]
    assert sum(g["attempted"] for g in online) == 12
    missing = [g for g in online if not g["delivered"]]
    assert sum(g["attempted"] for g in missing) == expected_missing
    if only_cut is not None:
        assert {g["cut"] for g in missing} == {only_cut}
        assert sum(g["valid"] for g in online) == 12 - expected_missing
    assert sum(g["valid"] for g in offline) == 16


def test_inconsistent_token_count_fails_and_clean_records_survive_retry(tmp_path, monkeypatch, groups):
    models = {key: FixtureModel(key) for key in MODEL_KEYS}
    study = Study(tmp_path, {ds: CONFIG for ds in groups}, "fixture", models)
    donor = models[MODEL_KEYS[0]]
    generate = donor.generate

    def bad_accounting(*args, **kwargs):
        result = generate(*args, **kwargs)
        if kwargs.get("stop_think"):
            result["output_tokens"] += 1
        return result

    with monkeypatch.context() as patch:
        patch.setattr(donor, "generate", bad_accounting)
        with pytest.raises(ctl.IntegrityError, match="실제 생성 토큰"):
            run.measure(study, groups, True)
    path = tmp_path / "canary-report/status.json"
    status = json.loads(path.read_text())
    assert status["state"] == "failed" and not status["finished"] and not status["all_attempts_recorded"]
    assert status["error"]["type"] == "IntegrityError"
    assert status["error"]["activity"]["method"] == "online"
    saved = {p: p.read_bytes() for p in (tmp_path / "sources").glob("*.json.gz")}
    assert len(saved) == 2 and not list(tmp_path.glob("results/*.json.gz"))
    run.measure(study, groups, True)
    assert json.loads(path.read_text())["state"] == "completed"
    assert all(p.read_bytes() == original for p, original in saved.items())
