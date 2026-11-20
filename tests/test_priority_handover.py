import copy
import os
from pathlib import Path
from unittest.mock import Mock

import pytest

from handoff import priority
from handoff.controlled import plan_cases
from handoff.core import atomic_json, digest, read_json


CONFIG = Path(__file__).parents[1] / "configs/controlled_qwen3_v4.json"


def cohort(tmp_path):
    config = read_json(CONFIG)
    config["seeds"] = [17]
    items = [{"id": f"mmlupro/validation/{n}", "dataset": "mmlupro"} for n in range(2)]
    plan = {"counts": {"mmlupro": 2}, "cases": plan_cases(config, items)}
    plan["fingerprint"] = digest(plan)
    atomic_json(tmp_path / "protocol.json", plan)
    return plan, priority.online_phase(plan, "mmlupro", 17)


def save(directory, plan, condition, *, status="completed", complete=True):
    row = {"condition": condition, "protocol": plan["fingerprint"], "status": status,
           "cost": {"metrics_complete": complete}}
    row["record_digest"] = digest(row)
    atomic_json(directory / "records" / (digest(condition) + ".json"), row)


def test_phase_needs_all_questions_and_all_28_conditions(tmp_path):
    plan, phase = cohort(tmp_path)
    assert len(phase) == 56
    plan = copy.deepcopy(plan)
    plan["cases"].remove(phase[-1])
    with pytest.raises(priority.PriorityError, match="28조건"):
        priority.online_phase(plan, "mmlupro", 17)


def test_last_missing_record_cannot_release_phase_and_existing_bytes_are_unchanged(tmp_path):
    plan, phase = cohort(tmp_path)
    for condition in phase[:-1]:
        save(tmp_path, plan, condition)
    before = {p: p.read_bytes() for p in (tmp_path / "records").glob("*.json")}
    cache = {}
    checked = priority.assess_phase(tmp_path, plan, phase, cache=cache)
    assert checked["saved"] == 55 and not checked["complete"]
    save(tmp_path, plan, phase[-1], status="quality_failure")
    checked = priority.assess_phase(tmp_path, plan, phase, cache=cache)
    assert checked["complete"] and checked["statuses"]["quality_failure"] == 1
    assert all(p.read_bytes() == value for p, value in before.items())


@pytest.mark.parametrize("mode", ["hash", "condition", "protocol", "unknown_cost", "interrupted"])
def test_corrupt_or_incomplete_measurements_cannot_authorize_transition(tmp_path, mode):
    plan, phase = cohort(tmp_path)
    save(tmp_path, plan, phase[0])
    path = tmp_path / "records" / (digest(phase[0]) + ".json")
    row = read_json(path)
    if mode == "hash":
        row["status"] = "unavailable"
    else:
        row.pop("record_digest")
        if mode == "condition":
            row["condition"] = phase[1]
        elif mode == "protocol":
            row["protocol"] = "other-run"
        elif mode == "unknown_cost":
            row["cost"]["metrics_complete"] = False
        else:
            row["status"] = "interrupted"
        row["record_digest"] = digest(row)
    atomic_json(path, row)
    with pytest.raises(priority.PriorityError):
        priority.assess_phase(tmp_path, plan, phase)


def fake_process(tmp_path, pid, argv, *, ticks="123", state="S"):
    root = tmp_path / str(pid)
    root.mkdir(exist_ok=True)
    # Field22 is starttime: index19 after the parenthesized executable name.
    fields = [state] + ["0"] * 18 + [ticks]
    (root / "stat").write_text(f"{pid} (python helper) " + " ".join(fields))
    (root / "cmdline").write_bytes(b"python\0" + b"\0".join(a.encode() for a in argv) + b"\0")


def test_only_identified_supervisor_is_signalled_and_pid_reuse_is_rejected(tmp_path):
    argv = ["-m", "handoff.controlled", "supervise", "/old-run"]
    fake_process(tmp_path, 123, argv)
    identity = priority.process_identity(123, argv, proc_root=tmp_path)
    kill = Mock()
    assert priority.signal_identified(identity, argv, proc_root=tmp_path, kill=kill)
    kill.assert_called_once_with(123, priority.signal.SIGTERM)
    fake_process(tmp_path, 123, argv, ticks="456")
    with pytest.raises(priority.PriorityError, match="재사용"):
        priority.signal_identified(identity, argv, proc_root=tmp_path, kill=kill)
    assert kill.call_count == 1


def test_foreign_owner_unknown_command_and_zombie_are_not_signal_targets(tmp_path):
    argv = ["-m", "handoff.controlled", "supervise", "/old-run"]
    fake_process(tmp_path, 123, argv)
    with pytest.raises(priority.PriorityError):
        priority.process_identity(123, argv, proc_root=tmp_path, uid=os.getuid()+1)
    with pytest.raises(priority.PriorityError):
        priority.process_identity(123, ["other-job"], proc_root=tmp_path)
    fake_process(tmp_path, 123, argv, state="Z")
    assert priority.process_identity(123, argv, proc_root=tmp_path) is None


def control_file(tmp_path):
    old = tmp_path / "old"
    plan, phase = cohort(old)
    control_dir = tmp_path / "control"
    control = {"old_run": str(old), "old_protocol": plan["fingerprint"], "dataset": "mmlupro",
               "seed": 17, "phase_digest": digest(phase), "new_run": str(tmp_path / "new"),
               "new_protocol": "new-protocol", "old_supervisor": {"pid": 123},
               "old_supervisor_argv": ["owned-supervisor"]}
    control["fingerprint"] = digest(control)
    atomic_json(control_dir / "control.json", control)
    return control_dir, control, old, plan, phase


def test_watcher_never_signals_before_current_online_cohort_finishes(tmp_path, monkeypatch):
    directory, control, old, plan, phase = control_file(tmp_path)
    for condition in phase[:-1]:
        save(old, plan, condition)
    monkeypatch.setattr(priority, "process_identity", lambda *a, **k: control["old_supervisor"])
    signalled = Mock(return_value=True)
    monkeypatch.setattr(priority, "signal_identified", signalled)
    def finish_last(_):
        assert signalled.call_count == 0
        assert not (directory / "phase_complete_permit.json").exists()
        save(old, plan, phase[-1])
    monkeypatch.setattr(priority.time, "sleep", finish_last)
    priority.watch(directory, interval=0)
    signalled.assert_called_once()
    assert read_json(directory / "phase_complete_permit.json")["saved"] == 56


def test_new_run_cannot_start_without_permit_or_before_all_online_rows(tmp_path, monkeypatch):
    from handoff import controlled
    directory, control, old, plan, phase = control_file(tmp_path)
    supervise = Mock()
    monkeypatch.setattr(controlled, "supervise", supervise)
    with pytest.raises(FileNotFoundError):
        priority.start(directory)
    atomic_json(directory / "phase_complete_permit.json", {"control": control["fingerprint"],
                                                           "record_set_digest": "untrusted"})
    with pytest.raises(priority.PriorityError, match="전체 온라인 완료"):
        priority.start(directory)
    supervise.assert_not_called()


def ready_control(tmp_path):
    directory, control, old, plan, phase = control_file(tmp_path)
    for condition in phase:
        save(old, plan, condition)
    checked = priority.assess_phase(old, plan, phase)
    atomic_json(directory / "phase_complete_permit.json", {"control": control["fingerprint"],
                                                          **checked})
    return directory, control, old, plan, phase


def test_new_run_starts_once_only_after_full_revalidation_and_empty_gpu(tmp_path, monkeypatch):
    from handoff import controlled
    directory, control, old, plan, phase = ready_control(tmp_path)
    monkeypatch.setattr(controlled, "verify", lambda _: ({"fingerprint": "new-protocol"}, {}, []))
    monkeypatch.setattr(priority.subprocess, "check_output", lambda *a, **k: "")
    monkeypatch.setattr(controlled, "revision", lambda: "pinned-new-code")
    def mark_execution(path):
        atomic_json(path / "execution.json", {"started": True})
    supervise = Mock(side_effect=mark_execution)
    monkeypatch.setattr(controlled, "supervise", supervise)
    priority.start(directory)
    supervise.assert_called_once_with(Path(control["new_run"]))
    with pytest.raises(priority.PriorityError, match="이미 시작"):
        priority.start(directory)
    assert supervise.call_count == 1


@pytest.mark.parametrize("mode", ["record_changed", "foreign_gpu", "new_protocol"])
def test_start_rejects_changed_proof_or_foreign_gpu_or_changed_new_protocol(tmp_path, monkeypatch, mode):
    from handoff import controlled
    directory, control, old, plan, phase = ready_control(tmp_path)
    new_protocol = "different" if mode == "new_protocol" else "new-protocol"
    monkeypatch.setattr(controlled, "verify", lambda _: ({"fingerprint": new_protocol}, {}, []))
    monkeypatch.setattr(priority.subprocess, "check_output", lambda *a, **k: "9999" if mode == "foreign_gpu" else "")
    supervise = Mock()
    monkeypatch.setattr(controlled, "supervise", supervise)
    if mode == "record_changed":
        save(old, plan, phase[0], status="quality_failure")
    with pytest.raises(priority.PriorityError):
        priority.start(directory)
    supervise.assert_not_called()


def test_watcher_exits_without_signal_if_owned_supervisor_disappears_before_completion(tmp_path, monkeypatch):
    directory, control, old, plan, phase = control_file(tmp_path)
    monkeypatch.setattr(priority, "process_identity", lambda *a, **k: None)
    signalled = Mock()
    monkeypatch.setattr(priority, "signal_identified", signalled)
    with pytest.raises(priority.PriorityError, match="완료 전"):
        priority.watch(directory, interval=0)
    signalled.assert_not_called()
    assert not (directory / "phase_complete_permit.json").exists()


def registration_fixture(tmp_path, monkeypatch):
    from handoff import controlled
    old, new, directory = tmp_path / "old", tmp_path / "new", tmp_path / "control"
    plan, phase = cohort(old)
    plan.pop("fingerprint")
    plan.update(code_revision="old-revision", code_digest="old-code", config_digest="same-config")
    plan["fingerprint"] = digest(plan)
    atomic_json(old / "protocol.json", plan)
    atomic_json(old / "config.json", {"frozen": True})
    atomic_json(old / "execution.json", {"pid": 124, "code_revision": "old-revision",
                                        "code_digest": "old-code", "protocol": plan["fingerprint"]})
    atomic_json(old / "supervisor_status.json", {"pid": 123, "worker_pid": 124,
                                               "protocol": plan["fingerprint"], "status": "running"})
    atomic_json(old / "heartbeat.json", {"condition": phase[0]})
    new_plan = {"fingerprint": "new-protocol", "counts": {"aime2025": 30}, "cases": [None] * 5400,
                "purpose": "research", "config_digest": "same-config", "automatic_retries": 0}
    monkeypatch.setattr(controlled, "verify", lambda _: (new_plan, {}, []))
    monkeypatch.setattr(priority, "process_identity", lambda pid, argv: {"pid": pid})
    return directory, old, new, plan, phase, new_plan


def test_registration_only_stages_proof_and_preserves_old_records(tmp_path, monkeypatch):
    directory, old, new, plan, phase, new_plan = registration_fixture(tmp_path, monkeypatch)
    save(old, plan, phase[0], status="quality_failure")
    before = {p: p.read_bytes() for p in old.rglob("*") if p.is_file()}
    signal = Mock()
    monkeypatch.setattr(priority, "signal_identified", signal)
    control = priority.register(directory, old, new, "mmlupro", 17, old_revision="old-revision")
    assert priority.load_control(directory)[0] == control
    assert all(p.read_bytes() == content for p, content in before.items())
    assert control["preserved_sha256"] and not (new / "execution.json").exists()
    signal.assert_not_called()
    priority.assert_preserved(control)
    atomic_json(old / "config.json", {"tampered": True})
    with pytest.raises(priority.PriorityError, match="변경"):
        priority.assert_preserved(control)


@pytest.mark.parametrize("mode", ["different_config", "started", "different_active_phase", "different_old_revision"])
def test_registration_rejects_unsafe_or_unmatched_handover(tmp_path, monkeypatch, mode):
    directory, old, new, plan, phase, new_plan = registration_fixture(tmp_path, monkeypatch)
    if mode == "different_config":
        new_plan["config_digest"] = "changed-config"
    elif mode == "started":
        atomic_json(new / "execution.json", {"started": True})
    elif mode == "different_active_phase":
        atomic_json(old / "heartbeat.json", {"condition": {"kind": "different"}})
    with pytest.raises(priority.PriorityError):
        priority.register(directory, old, new, "mmlupro", 17,
                          old_revision="other-code" if mode == "different_old_revision" else "old-revision")
    assert not (directory / "control.json").exists()
