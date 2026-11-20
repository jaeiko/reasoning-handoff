"""Finish the identified online cohort, then release only its owned old worker.

Never edit a running protocol or solver. A subsequent old-phase attempt may be
interrupted by the handover signal; it remains preserved and is not new data.
"""
from __future__ import annotations

import argparse
import hashlib
import os
import signal
import subprocess
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from .core import atomic_json, digest, read_json
from .runner import locked


ONLINE_KINDS = {"online", "online_self", "online_solo"}
TERMINAL_PHASE_STATUSES = {"completed", "quality_failure", "unavailable"}


class PriorityError(ValueError):
    pass


def assert_preserved(control):
    for path, expected in control.get("preserved_sha256", {}).items():
        if hashlib.sha256(Path(path).read_bytes()).hexdigest() != expected:
            raise PriorityError("기존 입력 또는 저장 기록이 변경됐습니다")


def register(directory, old_run, new_run, dataset, seed, *, old_revision):
    """Stage only a handover proof. Do not signal or launch a model here."""
    from . import controlled
    directory, old, new = Path(directory), Path(old_run).resolve(), Path(new_run).resolve()
    if directory.exists() or old == new:
        raise PriorityError("새 전환 경로와 별도의 새 실험 경로가 필요합니다")
    plan = read_json(old / "protocol.json")
    if digest({k: v for k, v in plan.items() if k != "fingerprint"}) != plan["fingerprint"]:
        raise PriorityError("기존 실행 계획의 해시가 다릅니다")
    phase = online_phase(plan, dataset, seed)
    checked = assess_phase(old, plan, phase)
    execution, supervisor = read_json(old / "execution.json"), read_json(old / "supervisor_status.json")
    if (plan["code_revision"] != old_revision or execution["code_revision"] != old_revision
            or execution["protocol"] != plan["fingerprint"]
            or execution["code_digest"] != plan["code_digest"]
            or supervisor.get("protocol") != plan["fingerprint"]
            or supervisor.get("status") != "running"):
        raise PriorityError("기존 실험의 실행 신원 또는 감독 상태가 다릅니다")
    argv = ["-m", "handoff.controlled", "supervise", str(old)]
    identity = process_identity(supervisor["pid"], argv)
    worker = process_identity(execution["pid"], ["-m", "handoff.controlled", "run", str(old)])
    if identity is None or worker is None or supervisor.get("worker_pid") != worker["pid"]:
        raise PriorityError("식별한 기존 실험과 실행기가 살아 있어야 합니다")
    if not checked["complete"] and read_json(old / "heartbeat.json").get("condition") not in phase:
        raise PriorityError("기존 실행기가 보호할 온라인 비교를 진행하고 있지 않습니다")
    new_plan, _, _ = controlled.verify(new)
    if (new_plan["counts"] != {"aime2025": 30} or new_plan["purpose"] != "research"
            or len(new_plan["cases"]) != 5400
            or new_plan["config_digest"] != plan["config_digest"]
            or new_plan["automatic_retries"] != 0
            or (new / "execution.json").exists() or any((new / "records").glob("*.json"))):
        raise PriorityError("동일 설정의 아직 시작하지 않은 새 AIME30 전체 실험이 필요합니다")
    preserved = list((old / "inputs").glob("*")) + list((old / "records").glob("*.json"))
    preserved += [old / n for n in ("protocol.json", "config.json", "execution.json")]
    control = {"old_run": str(old), "old_protocol": plan["fingerprint"], "dataset": dataset,
               "seed": seed, "phase_digest": digest(phase), "new_run": str(new),
               "new_protocol": new_plan["fingerprint"], "old_supervisor": identity,
               "old_worker": worker, "old_supervisor_argv": argv,
               "preserved_sha256": {str(p): hashlib.sha256(p.read_bytes()).hexdigest()
                                    for p in preserved if p.is_file()},
               "at_utc": datetime.now(timezone.utc).isoformat(), "automatic_retry": False}
    control["fingerprint"] = digest(control)
    directory.mkdir(parents=True, exist_ok=False)
    atomic_json(directory / "control.json", control)
    return control


def online_phase(plan, dataset, seed):
    if dataset not in plan["counts"]:
        raise PriorityError("요청한 데이터셋이 기존 계획에 없습니다")
    phase = [c for c in plan["cases"] if c["dataset"] == dataset and c["seed"] == seed
             and c["kind"] in ONLINE_KINDS]
    if (not phase or len({digest(c) for c in phase}) != len(phase)
            or len({c["item_id"] for c in phase}) != plan["counts"][dataset]):
        raise PriorityError("전체 문항의 유일한 온라인 조건이 필요합니다")
    per_item = Counter(c["item_id"] for c in phase)
    if set(per_item.values()) != {28}:
        raise PriorityError("각 문항의 온라인28조건 전체가 필요합니다")
    indices = [i for i, c in enumerate(plan["cases"])
               if c["dataset"] == dataset and c["seed"] == seed and c["kind"] in ONLINE_KINDS]
    if indices != list(range(indices[0], indices[-1] + 1)):
        raise PriorityError("보호할 온라인 비교가 연속된 한 단계가 아닙니다")
    return phase


def assess_phase(directory, plan, phase, *, cache=None):
    """Missing, partial, tampered or unknown-cost records cannot release a job."""
    directory = Path(directory)
    cache = {} if cache is None else cache
    statuses = Counter()
    saved = 0
    for condition in phase:
        key = digest(condition)
        path = directory / "records" / (key + ".json")
        if not path.exists():
            continue
        stat = path.stat()
        signature = (stat.st_size, stat.st_mtime_ns)
        previous = cache.get(key)
        if previous and previous[0] == signature:
            status, complete, row_digest = previous[1:]
        else:
            row = read_json(path)
            body = {k: v for k, v in row.items() if k != "record_digest"}
            if (row.get("condition") != condition or row.get("protocol") != plan["fingerprint"]
                    or row.get("record_digest") != digest(body)):
                raise PriorityError("보호할 온라인 기록의 내용·조건·출처가 다릅니다")
            status = row.get("status")
            complete = row.get("cost", {}).get("metrics_complete") is True
            row_digest = row["record_digest"]
            cache[key] = (signature, status, complete, row_digest)
        if status not in TERMINAL_PHASE_STATUSES or not complete:
            raise PriorityError("보호할 온라인 비교에 중단·실행 실패·비용 미상 기록이 있습니다")
        saved += 1
        statuses[status] += 1
    return {"planned": len(phase), "saved": saved, "complete": saved == len(phase),
            "statuses": dict(statuses), "record_set_digest": digest(sorted(
                (key, value[-1]) for key, value in cache.items()))}


def process_identity(pid, expected_argv, *, proc_root=Path("/proc"), uid=None):
    """PID, start time, uid and exact argv identify the only signal target."""
    root = Path(proc_root) / str(pid)
    if not root.exists():
        return None
    fields = (root / "stat").read_text().rsplit(")", 1)[1].split()
    if fields[0] == "Z":
        return None
    argv = (root / "cmdline").read_bytes().rstrip(b"\0").split(b"\0")
    argv = [part.decode() for part in argv]
    owner = root.stat().st_uid
    if owner != (os.getuid() if uid is None else uid) or argv[1:] != expected_argv:
        raise PriorityError("기존 실험 프로세스의 소유자 또는 명령이 다릅니다")
    return {"pid": pid, "start_ticks": fields[19], "uid": owner, "argv": argv}


def signal_identified(identity, expected_argv, *, proc_root=Path("/proc"), kill=os.kill):
    current = process_identity(identity["pid"], expected_argv, proc_root=proc_root, uid=identity["uid"])
    if current is None:
        return False
    if current != identity:
        raise PriorityError("PID가 재사용됐습니다; 종료하지 않습니다")
    kill(identity["pid"], signal.SIGTERM)
    return True


def load_control(directory):
    directory = Path(directory)
    control = read_json(directory / "control.json")
    body = {k: v for k, v in control.items() if k != "fingerprint"}
    if digest(body) != control.get("fingerprint"):
        raise PriorityError("전환 계획이 변경됐습니다")
    plan = read_json(Path(control["old_run"]) / "protocol.json")
    if plan["fingerprint"] != control["old_protocol"]:
        raise PriorityError("기존 실행 계획이 바뀌었습니다")
    body = {k: v for k, v in plan.items() if k != "fingerprint"}
    if digest(body) != plan["fingerprint"]:
        raise PriorityError("기존 실행 계획의 해시가 다릅니다")
    phase = online_phase(plan, control["dataset"], control["seed"])
    if digest(phase) != control["phase_digest"]:
        raise PriorityError("보호할 온라인 조건이 변경됐습니다")
    return control, plan, phase


def watch(directory, *, interval=5):
    directory = Path(directory)
    control, plan, phase = load_control(directory)
    cache = {}
    with locked(directory / ".watcher"):
        while True:
            checked = assess_phase(control["old_run"], plan, phase, cache=cache)
            atomic_json(directory / "watch_status.json", {"state": "waiting_for_current_online", **checked,
                        "at_utc": datetime.now(timezone.utc).isoformat()})
            if checked["complete"]:
                # Re-read every protected record before authorizing a handover.
                checked = assess_phase(control["old_run"], plan, phase)
                assert_preserved(control)
                atomic_json(directory / "phase_complete_permit.json",
                            {"control": control["fingerprint"], **checked,
                             "at_utc": datetime.now(timezone.utc).isoformat()})
                sent = signal_identified(control["old_supervisor"], control["old_supervisor_argv"])
                atomic_json(directory / "watch_status.json", {
                    "state": "online_complete_handover_requested", **checked, "signal_sent": sent,
                    "at_utc": datetime.now(timezone.utc).isoformat(),
                    "protected_online_records_preserved": True,
                    "subsequent_old_phase_attempts": "preserved; any interrupted attempt remains visible"})
                return
            current = process_identity(control["old_supervisor"]["pid"], control["old_supervisor_argv"])
            if current != control["old_supervisor"]:
                raise PriorityError("온라인 완료 전 기존 감독 프로세스가 종료되거나 바뀌었습니다")
            time.sleep(interval)


def start(directory):
    """Call under the shared GPU flock. Missing completion proof fails closed."""
    from . import controlled
    directory = Path(directory)
    control, plan, phase = load_control(directory)
    permit = read_json(directory / "phase_complete_permit.json")
    checked = assess_phase(control["old_run"], plan, phase)
    if (permit.get("control") != control["fingerprint"] or not checked["complete"]
            or permit.get("record_set_digest") != checked["record_set_digest"]):
        raise PriorityError("전체 온라인 완료 증거가 없으므로 새 GPU 작업을 시작하지 않습니다")
    assert_preserved(control)
    new = Path(control["new_run"])
    new_plan, _, _ = controlled.verify(new)
    if new_plan["fingerprint"] != control["new_protocol"] or (new / "execution.json").exists():
        raise PriorityError("새 실행 계획이 다르거나 이미 시작됐습니다")
    gpu = subprocess.check_output(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"], text=True).strip()
    if gpu:
        raise PriorityError("다른 GPU 작업이 남아 있습니다; 종료하거나 재시도하지 않습니다")
    atomic_json(directory / "start_status.json", {"state": "starting_new_aime", **checked,
                "at_utc": datetime.now(timezone.utc).isoformat(),
                "new_run": str(new), "code_revision": controlled.revision()})
    controlled.supervise(new)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["watch", "start"])
    parser.add_argument("directory")
    args = parser.parse_args()
    try:
        globals()[args.command](args.directory)
    except BaseException as error:
        atomic_json(Path(args.directory) / (args.command + "_failure.json"), {
            "state": "blocked_without_retry", "at_utc": datetime.now(timezone.utc).isoformat(),
            "error_type": type(error).__name__, "error": str(error), "automatic_retry": False,
            "old_results_preserved": True})
        raise


if __name__ == "__main__":
    main()
