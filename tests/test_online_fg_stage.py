"""Online free generation stage: the plan must match what the stage stores.

Regression coverage for the review findings on the online_fg implementation:
the plan registered for an FG-only run folder must contain exactly the FG
jobs (no forever-incomplete solo/force cases), the stored record keys must
equal the planned keys, and an online FG row must carry its own judgment
candidate (its donor is regenerated live, so the paired force prefix is not
guaranteed identical).
"""
import json
from pathlib import Path

from handoff.core import digest
from handoff.judgment import candidate_id
from handoff.plan import planned_cases
from handoff.runner import run

ROOT = Path(__file__).parents[1]
DATA = ROOT / "tests/fixtures/synthetic.jsonl"


def _config(tmp_path, **changes):
    config = json.loads((ROOT / "configs/pilot_qwen3_4b_8b_v2.json").read_text(encoding="utf-8"))
    config.update({"receiver_free_generation": True,
                   "online_provider_budgets": [256], **changes})
    path = tmp_path / "online_fg.json"
    path.write_text(json.dumps(config), encoding="utf-8")
    return path


def _items():
    return [json.loads(line) for line in DATA.read_text(encoding="utf-8").splitlines()]


def _rows(directory):
    return [json.loads(p.read_text(encoding="utf-8"))
            for p in (directory / "records").glob("*.json")]


def test_online_fg_only_plan_registers_only_fg_jobs(tmp_path):
    config = json.loads(_config(tmp_path).read_text(encoding="utf-8"))
    cases = planned_cases(config, _items(), "qwen3_4b", "qwen3_8b",
                          online_free_generation=True, online_fg_only=True)
    assert cases
    assert {c["condition"] for c in cases.values()} == {"online_handoff_fg"}
    # Without the fg-only flag the online plan still carries solo+force jobs.
    full = planned_cases(config, _items(), "qwen3_4b", "qwen3_8b",
                         online_free_generation=True)
    assert {"online_handoff", "online_handoff_fg"} <= {
        c["condition"] for c in full.values()}


def test_online_fg_plan_keys_equal_stored_keys(tmp_path):
    config_path, out = _config(tmp_path), tmp_path / "run"
    run(config_path, DATA, out, "mock", "online_fg",
        provider="qwen3_4b", receiver="qwen3_8b")
    plan = json.loads((out / "plan.json").read_text(encoding="utf-8"))
    rows = _rows(out)
    assert rows
    assert set(plan["cases"]) == {digest(r["key"]) for r in rows}
    assert {tuple(c["key"]) for c in plan["cases"].values()} == {
        tuple(r["key"]) for r in rows}
    for row in rows:
        assert row["condition"] == "online_handoff_fg"
        assert row["receiver_thinking"] is True
        assert row["continuation"]["text"]
        # Own candidate: the force-pair candidate would be the digest of the
        # force key, which must NOT be reused for a live-regenerated donor.
        assert candidate_id(row) == digest(row["key"])
        assert candidate_id(row) != digest(["online", "handoff", *row["key"][2:]])
