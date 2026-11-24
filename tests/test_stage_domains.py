import json
from pathlib import Path

import pytest

from handoff import stage_domains as domains
from handoff.contracts import answer_domain, answer_value_valid
from handoff.controlled import plan_cases, STOP_INSTRUCTION, receiver_prefix, validate
from handoff.core import digest, evaluate_output, question_prompt
from handoff.stage_queue import JOBS, SEEDS


def test_public_domains_score_original_values_and_hide_donor_fields():
    item = {
        "id": "aime2025/test/0",
        "dataset": "aime2025",
        "kind": "integer",
        "question": "Find the base for 97.",
        "answer": "70",
        "stage_schema": {"mode": "math", "view": "Find the base for [dividend]."},
    }
    assert answer_domain(item) == {"kind": "integer_range", "minimum": 0, "maximum": 999}
    assert answer_value_valid("0", item) and answer_value_valid("999", item)
    assert not answer_value_valid("1000", item)
    assert "97" not in domains.donor_prompt(item) and "97" in question_prompt(item, 3)
    assert domains.donor_prompt(item) == domains.donor_prompt({**item, "answer": "999"})
    for predicted, score in (("70", True), ("71", False)):
        s = f"<answer>{predicted}</answer>"
        assert evaluate_output({"text": s, "raw_text": s}, item, True, True)["correct"] is score
    for name, cap in JOBS:
        conf = json.loads(
            (
                Path(__file__).resolve().parents[1] / "configs/pilot_mmlupro_evidence.json"
            ).read_text()
        )
        del conf["evidence_pilot"]
        conf.update(
            stage_pilot=True,
            online_datasets=[name],
            online_budgets=[cap],
            online_short_source_budget=cap,
            seeds=SEEDS,
        )
        cases = plan_cases(validate(conf), [{**item, "dataset": name}])
        for seed in SEEDS:
            arms = [c for c in cases if c["seed"] == seed]
            assert len(arms) == 5 and {c.get("stage_cut", "solo_capped") for c in arms} == {
                "fixed",
                "plan",
                "relation",
                "no_hint",
                "solo_capped",
            }
            assert all(
                c["receiver_budget"] == 0 and receiver_prefix(c, "").count(STOP_INSTRUCTION) == 1
                for c in arms
                if "stage_cut" in c
            )


def test_story_location_filter_respects_whole_words_and_citations():
    item = {
        "dataset": "musr",
        "stage_schema": {
            "mode": "story",
            "sentences": 9,
            "locations": ["piano", "producer's desk"],
        },
    }
    plan = "Track who saw the object move."
    good = plan + "</plan><relation>S1 and S6: Emma missed the later move.</relation>"
    assert domains.packet(good, "relation", item, True)[1] == "accepted"
    for bad in (
        good.replace("S6", "S1"),
        good.replace("S6", "S15"),
        good.replace("later move", "PIANO"),
        good.replace("later move", "producer’s desk"),
    ):
        assert domains.packet(bad, "relation", item, True)[0] == ""
    assert not domains.packet("The answer is A", "fixed", item, False)[0]
    assert not domains.packet(plan, "plan", item, False)[0]


def test_intermediate_equations_and_duplicate_mask_validation():
    assert domains.symbolic_step("speed = length / duration")
    for bad in ("result = 123", "a + b", "x = 2 = 3", "obj.method(x) = 3", "a = [b,c]", "a+b = 42"):
        assert not domains.symbolic_step(bad)
    assert domains.math_view("100 plus 100", [["100", "[bound]", 2]]) == "[bound] plus [bound]"
    with pytest.raises(ValueError):
        domains.math_view("100 plus 100", [["100", "[bound]", 1]])
    with pytest.raises(ValueError):
        domains.verify_input("aime2025", [], {"content_sha256": digest([])})


def test_failed_qualification_keeps_other_jobs_running(tmp_path, monkeypatch):
    from handoff import stage_queue as queue
    from handoff.core import atomic_json, read_json

    jobs = []
    for name, cap in queue.JOBS:
        tag = f"{name}-{cap}"
        (tmp_path / tag).mkdir()
        jobs.append({"name": tag, "fingerprint": tag, "cases": 20})
    atomic_json(tmp_path / "queue.json", {"revision": "test", "jobs": jobs})
    monkeypatch.setattr(queue, "revision", lambda: "test")
    monkeypatch.setattr(
        queue, "verify", lambda p: ({"fingerprint": p.name, "cases": range(20)}, {}, [])
    )
    monkeypatch.setattr(queue.subprocess, "check_output", lambda *a, **kw: "")
    issued = []
    monkeypatch.setattr(
        queue.subprocess, "run", lambda cmd, **kw: issued.append((Path(cmd[4]).name, cmd[5:]))
    )

    def qualify(path, count):
        if path.name == jobs[0]["name"]:
            raise queue.IntegrityError("test qualification error")
        return {"saved": count}

    monkeypatch.setattr(queue, "qualify", qualify)
    finished = []
    monkeypatch.setattr(queue, "summarize_run", lambda p: finished.append(p.name))
    with pytest.raises(RuntimeError, match="One or more jobs failed"):
        queue.run_queue(tmp_path)
    status = read_json(tmp_path / "queue-status.json")
    assert status["jobs"][jobs[0]["name"]] == "failed"
    assert (tmp_path / jobs[0]["name"] / "queue-error.json").is_file()
    assert (jobs[0]["name"], ["--resume"]) not in issued
    assert finished == [j["name"] for j in jobs[1:]]
