"""Read saved run progress and publish snapshots beside a controlled run."""

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import tempfile
import time
import zipfile
import zlib

from .core import atomic_json, read_json


def sidecar(directory, suffix):
    return directory.with_name(directory.name + suffix)


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def process_scope():
    try:
        boot = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
        return [boot, os.readlink("/proc/self/ns/pid")]
    except OSError:
        return None


def process_start(pid):
    fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[-1].split()
    return fields[19] if fields[0] not in {"Z", "X"} else None


def mark_launch(directory, phase, stage, pid, exit_code=None, archive_published=None):
    try:
        start = process_start(pid)
    except (OSError, IndexError):
        start = None
    atomic_json(sidecar(directory, ".launch.json"), {
        "timestamp_utc": utc_now(),
        "phase": phase,
        "stage": stage,
        "pid": pid,
        "process_scope": process_scope(),
        "process_start": start,
        "exit_code": exit_code,
        "archive_published": archive_published,
    })


def launcher_alive(launch):
    scope = launch.get("process_scope")
    start = launch.get("process_start")
    pid = launch.get("pid")
    if not (scope and scope == process_scope() and start and type(pid) is int and pid > 1):
        return None
    try:
        return process_start(pid) == start
    except FileNotFoundError:
        return False
    except (OSError, IndexError):
        return None


def run_events(path, fingerprint):
    events = {}
    try:
        with path.open(encoding="utf-8", errors="replace") as handle:
            for line in handle:
                try:
                    event = json.loads(line)
                except json.JSONDecodeError:
                    continue  # A writer may still be appending the last line.
                if (not isinstance(event, dict) or event.get("fingerprint") != fingerprint
                        or not isinstance(event.get("timestamp_utc"), str)):
                    continue
                kind = event.get("event")
                if isinstance(kind, str):
                    events[kind] = event
                    events["last"] = event
    except FileNotFoundError:
        pass
    return events


def archive_error(directory, record_names):
    """Check CRCs and bind the archive to this run's saved evidence."""
    try:
        with zipfile.ZipFile(sidecar(directory, ".zip")) as archive:
            names = archive.namelist()
            root = directory.name + "/"
            records = {
                name.removeprefix(root + "records/") for name in names
                if name.startswith(root + "records/") and name.endswith(".json")
            }
            if len(names) != len(set(names)) or records != record_names:
                return "ZIP의 기록 목록이 현재 실행 폴더와 다릅니다."
            if bad_file := archive.testzip():
                return f"ZIP CRC 오류: {bad_file}"
            paths = ["manifest.json", "plan.json", "audit.json", "run_status.json"]
            paths.extend("records/" + name for name in record_names)
            for name in paths:
                if archive.read(root + name) != (directory / name).read_bytes():
                    return f"ZIP과 실행 폴더의 내용이 다릅니다: {name}"
    except (OSError, KeyError, ValueError, zipfile.BadZipFile, EOFError, RuntimeError, zlib.error) as error:
        return f"ZIP 읽기 또는 무결성 확인 실패: {error}"
    return None


def snapshot(directory):
    directory = Path(directory).resolve()
    unreadable = {}

    def read(path):
        try:
            value = read_json(path)
        except FileNotFoundError:
            return {}
        except (OSError, ValueError) as error:
            unreadable[path.name] = str(error)
            return {}
        if not isinstance(value, dict):
            unreadable[path.name] = "JSON 객체가 아닙니다."
            return {}
        return value

    launch_path = sidecar(directory, ".launch.json")
    launch = read(launch_path)
    alive = launcher_alive(launch)
    if alive is False and launch.get("phase") != "finished":
        # The launcher may have published its final state since our first read.
        launch = read(launch_path)
    status = read(directory / "run_status.json")
    manifest = read(directory / "manifest.json")
    plan = read(directory / "plan.json")
    audit = read(directory / "audit.json")
    fingerprint = manifest.get("fingerprint")
    cases = plan.get("cases", {})
    if not isinstance(cases, dict) or not all(
        isinstance(case, dict) and isinstance(case.get("condition"), str) for case in cases.values()
    ):
        unreadable["plan.json"] = "계획의 cases 형식이 잘못되었습니다."
        cases = {}
    record_names = {path.name for path in (directory / "records").glob("*.json") if path.is_file()}
    expected_names = {case_id + ".json" for case_id in cases}
    complete = bool(cases and record_names == expected_names)
    audit_ok = (
        audit.get("ok") is True and audit.get("integrity_ok") is True and audit.get("complete") is True
        and bool(fingerprint) and fingerprint == audit.get("fingerprint") == plan.get("fingerprint")
        and audit.get("actual_records") == audit.get("expected_records") == len(cases)
    )
    totals = Counter(case["condition"] for case in cases.values())
    saved = Counter(cases[name[:-5]]["condition"] for name in record_names & expected_names)
    events = run_events(directory / "logs/events.jsonl", fingerprint)
    last = events.get("last", {})
    phase = launch.get("phase")
    exit_code = launch.get("exit_code") if phase == "finished" else status.get("exit_code")
    zip_path = sidecar(directory, ".zip")
    archive_state = "pending" if not zip_path.is_file() else "present"
    if phase == "finished" and type(exit_code) is int and exit_code != 0:
        state, detail = "failed", "실행기 종료코드가 0이 아닙니다."
        if launch.get("archive_published") is False:
            archive_state = "failed"
    elif phase and phase != "finished":
        if alive is True:
            state, detail = "running", "실행기 프로세스가 확인되었습니다."
        elif type(exit_code) is int and exit_code != 0:
            state, detail = "failed", "작업 실패가 기록되었습니다. 압축 완료 여부는 미확인입니다."
        else:
            state, detail = "exit_unrecorded", "실행기의 최종 종료·압축 상태가 기록되지 않았습니다."
    elif type(exit_code) is not int:
        state, detail = "exit_unrecorded", "종료코드와 현재 실행 여부를 확인할 수 없습니다."
        if not (directory.exists() or launch or zip_path.exists()):
            state, detail = "waiting_for_launch", "실행 폴더와 시작 기록을 기다립니다."
    elif exit_code != 0:
        state, detail = "failed", "작업 종료코드가 0이 아닙니다."
    elif not complete or not audit_ok or unreadable:
        state, detail = "incomplete", "계획 기록과 감사 통과를 모두 확인하지 못했습니다."
    elif (
        type(status.get("exit_code")) is not int or status["exit_code"] != 0
        or (phase and launch.get("archive_published") is not True)
    ):
        state, detail = "failed", "작업 종료 또는 ZIP 발행 상태가 일치하지 않습니다."
    elif not zip_path.is_file() and not phase:
        state, detail = "exit_unrecorded", "작업 종료코드는 0이며 ZIP 완료 여부는 미확인입니다."
    elif error := archive_error(directory, record_names):
        archive_state = "failed" if phase else "unverified"
        state, detail = ("failed" if phase else "exit_unrecorded"), error
    else:
        state, detail, archive_state = "completed", "종료코드·감사·계획 기록·ZIP 확인을 마쳤습니다.", "verified"

    if phase is None or phase == "run":
        phase = last.get("event", phase or "unknown")
        key = last.get("key")
        if isinstance(key, list) and len(key) >= 2 and all(isinstance(v, str) for v in key[:2]):
            phase += "/" + ("online_" + key[1] if key[0] == "online" else key[0])
    return {
        "timestamp_utc": utc_now(), "directory": str(directory), "state": state, "detail": detail,
        "phase": phase, "stage": launch.get("stage"),
        "launcher_alive": alive, "exit_code": exit_code,
        "record_files": len(record_names), "planned_records": len(cases) if cases else None,
        "planned_records_present": len(record_names & expected_names), "plan_complete": complete,
        "by_condition": {k: {"saved": saved[k], "planned": totals[k]} for k in sorted(totals)},
        "audit_passed": audit_ok, "fingerprint": fingerprint,
        "archive": archive_state, "archive_path": str(zip_path),
        "last_event": last or None, "last_request": events.get("request_started"),
        "last_save": events.get("case_saved"), "unreadable": unreadable,
    }


def format_snapshot(result):
    lines = [
        f"{result['timestamp_utc']}  {result['state']} — {result['detail']}",
        f"단계 {result['phase']}  기록 {result['record_files']}/{result['planned_records'] or '?'}"
        f"  종료코드 {result['exit_code']}  감사 {result['audit_passed']}  ZIP {result['archive']}",
    ]
    lines.extend(
        f"  {condition} {counts['saved']}/{counts['planned']}"
        for condition, counts in result["by_condition"].items()
    )
    for label, name in [("마지막 요청", "last_request"), ("마지막 저장", "last_save")]:
        if event := result[name]:
            lines.append(f"{label} {event['timestamp_utc']}  {event.get('key')}")
    return "\n".join(lines) + "\n"


def save_snapshot(directory, result, message):
    atomic_json(sidecar(directory, ".progress.json"), result)
    path = sidecar(directory, ".progress.txt")
    temp = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent, prefix="." + path.name, delete=False
        ) as handle:
            temp = Path(handle.name)
            handle.write(message)
        temp.replace(path)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description="실행기 진행 기록과 ZIP을 확인합니다.")
    commands = parser.add_subparsers(dest="action", required=True)
    watch = commands.add_parser("watch")
    watch.add_argument("directory", type=Path)
    watch.add_argument("--interval", type=float, default=10)
    watch.add_argument("--once", action="store_true")
    mark = commands.add_parser("mark")
    mark.add_argument("directory", type=Path)
    mark.add_argument("phase")
    mark.add_argument("stage")
    mark.add_argument("pid", type=int)
    mark.add_argument("--exit-code", type=int)
    mark.add_argument("--archive-published", choices=("yes", "no"))
    args = parser.parse_args()
    directory = args.directory.resolve()
    if args.action == "mark":
        mark_launch(directory, args.phase, args.stage, args.pid, args.exit_code, {
            None: None, "yes": True, "no": False,
        }[args.archive_published])
        return 0
    if not 0 < args.interval < float("inf"):
        parser.error("--interval must be positive and finite")
    try:
        while True:
            result = snapshot(directory)
            message = format_snapshot(result)
            save_snapshot(directory, result, message)
            print(message, end="", flush=True)
            if result["state"] == "completed":
                return 0
            if result["state"] in {"failed", "incomplete"}:
                return 1
            if args.once or result["launcher_alive"] is False:
                return 3
            time.sleep(args.interval)
    except KeyboardInterrupt:
        print("진행 확인을 종료했습니다.", flush=True)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
