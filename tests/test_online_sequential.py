"""Online handoff on one GPU: one resident model, donor halves saved, receivers run after a swap."""
import json
from pathlib import Path

import pytest

from handoff import runner
from handoff.backend import MockBackend
from handoff.core import read_json
from handoff.runner import run, validate_config


ROOT = Path(__file__).parents[1]
DATA = ROOT / "tests/fixtures/synthetic.jsonl"
TIMING_FIELDS = {"fingerprint", "timing_regime", "online_timing_scope"}


def config(tmp_path, execution=None):
    cfg = json.loads((ROOT / "configs/pilot_qwen35.json").read_text())
    if execution:
        cfg["online_execution"] = execution
    path = tmp_path / f"config-{execution or 'resident'}.json"
    path.write_text(json.dumps(cfg))
    return path


def online_records(directory):
    rows = [read_json(p) for p in (directory / "records").glob("*.json")]
    return {json.dumps(r["key"]): {k: v for k, v in r.items() if k not in TIMING_FIELDS}
            for r in rows if r["key"][0] == "online"}


def track_models(monkeypatch):
    resident, loads, create = set(), [], runner.create_backend

    def tracked(name, spec, device, dtype, *options):
        assert not resident, "two models resident on one GPU"
        model = create(name, spec, device, dtype, *options)
        resident.add(spec.key)
        loads.append(spec.key)
        close = getattr(model, "close", lambda: None)

        def closing():
            resident.discard(spec.key)
            close()

        model.close = closing
        return model

    monkeypatch.setattr(runner, "create_backend", tracked)
    return loads


def test_sequential_online_matches_resident_records_with_one_model_at_a_time(tmp_path, monkeypatch):
    resident, sequential = tmp_path / "resident", tmp_path / "sequential"
    run(config(tmp_path), DATA, resident, "mock", "online", both_directions=True)
    loads = track_models(monkeypatch)
    run(config(tmp_path, "sequential_single_gpu"), DATA, sequential, "mock", "online", both_directions=True)
    expected = online_records(resident)
    assert expected and online_records(sequential) == expected
    # First model: its donors and the other direction's solos; second: everything it can serve;
    # first again: receivers of the second model's donors.
    assert len(loads) == 3 and loads[0] == loads[2] != loads[1]
    rows = [read_json(p) for p in (sequential / "records").glob("*.json")]
    assert {r["timing_regime"] for r in rows} == {runner.SEQUENTIAL_TIMING}
    assert all(r["online_timing_scope"] == runner.SEQUENTIAL_TIMING_SCOPE for r in rows)
    handoffs = [r for r in rows if r["condition"] == "online_handoff"]
    assert len(list((sequential / "online_donors").glob("*.json"))) == len(handoffs)


def test_interrupted_receiver_phase_resumes_without_repeating_donors(tmp_path, monkeypatch):
    cfg = config(tmp_path, "sequential_single_gpu")
    output = tmp_path / "run"
    calls = {"donor": 0, "receiver": 0}
    generate = MockBackend.generate
    fail = {"at": 3}

    def counted(self, prompt, *args, stop_think=False, **kwargs):
        if "Reply with <answer>A</answer>." in prompt:  # Warm-up, not a study request.
            return generate(self, prompt, *args, stop_think=stop_think, **kwargs)
        role = "donor" if stop_think else "receiver"
        calls[role] += 1
        if role == "receiver" and calls["receiver"] == fail["at"]:
            raise KeyboardInterrupt
        return generate(self, prompt, *args, stop_think=stop_think, **kwargs)

    monkeypatch.setattr(MockBackend, "generate", counted)
    with pytest.raises(KeyboardInterrupt):
        run(cfg, DATA, output, "mock", "online", provider="qwen35_4b", receiver="qwen3_8b")
    donors = calls["donor"]
    assert donors == len(list((output / "online_donors").glob("*.json"))) > 0
    fail["at"] = None
    run(cfg, DATA, output, "mock", "online", provider="qwen35_4b", receiver="qwen3_8b")
    assert calls["donor"] == donors, "saved donor halves are reused, not regenerated"
    rows = online_records(output)
    assert rows and all(r["status"] == "completed" for r in rows.values())


def test_tampered_donor_half_is_rejected(tmp_path):
    cfg = config(tmp_path, "sequential_single_gpu")
    output = tmp_path / "run"
    run(cfg, DATA, output, "mock", "online", provider="qwen35_4b", receiver="qwen3_8b")
    path = next((output / "online_donors").glob("*.json"))
    row = read_json(path)
    row["fingerprint"] = "other"
    path.write_text(json.dumps(row))
    for record in (output / "records").glob("*.json"):
        if read_json(record).get("condition") == "online_handoff":
            record.unlink()
    with pytest.raises(ValueError, match="제공 풀이"):
        run(cfg, DATA, output, "mock", "online", provider="qwen35_4b", receiver="qwen3_8b")


def test_unknown_online_execution_is_rejected():
    cfg = json.loads((ROOT / "configs/pilot_qwen35.json").read_text())
    cfg["online_execution"] = "swap_every_request"
    with pytest.raises(ValueError, match="online_execution"):
        validate_config(cfg)
