#!/usr/bin/env python3
"""Wait for one identified Backend.AI experiment process without sending signals."""

from __future__ import annotations

import os
from pathlib import Path
import select
import subprocess
import sys
import time


def _start_time(process):
    return (process / "stat").read_text().rsplit(")", 1)[1].split()[19]


def _identified(command):
    return ("run_backendai_smoke_v2.sh" in command
            or ("handoff.cli" in command and " run " in " " + command + " "))


def _portable_info(pid):
    result = subprocess.run(["ps", "-p", str(pid), "-o", "uid=,lstart=,stat=,args="],
                            capture_output=True, text=True, check=False)
    if result.returncode == 1 and not result.stdout.strip():
        return None
    fields = result.stdout.strip().split(None, 7)
    if result.returncode or len(fields) != 8:
        raise ValueError("실험 프로세스의 동일성을 확인하지 못했습니다. 종료로 간주하지 않습니다")
    if int(fields[0]) != os.getuid():
        raise ValueError("다른 사용자의 프로세스에는 대기하지 않습니다")
    if fields[6].startswith("Z"):
        return None
    return " ".join(fields[1:6]), fields[7]


def _portable_identified(pid, expected_start=None):
    info = _portable_info(pid)
    if info is not None and expected_start is not None and info[0] != expected_start:
        raise ValueError("대상 PID가 재사용됐습니다. 새 GPU 실행을 시작하지 않습니다")
    if info is not None and not _identified(info[1]):
        # argv can disappear during exit, just before ps reports a zombie.
        # Re-observe that transition once; never call a persistent unknown job dead.
        time.sleep(0.05)
        current = _portable_info(pid)
        if current is not None and current[0] != info[0]:
            raise ValueError("대상 PID가 재사용됐습니다. 새 GPU 실행을 시작하지 않습니다")
        if current is not None and not _identified(current[1]):
            raise ValueError("해당 PID는 handoff 실험 프로세스가 아닙니다")
        return current
    return info


def _wait_portable(pid):
    before = _portable_identified(pid)
    if before is None:
        print(f"이전 PID {pid}는 이미 종료됐습니다.", flush=True)
        return
    while True:
        current = _portable_identified(pid, before[0])
        if current is None:
            break
        time.sleep(0.2)
    print(f"이전 실험 PID {pid} 종료 확인. 새 실험을 시작합니다.", flush=True)


def wait_for_run(pid):
    if isinstance(pid, bool) or not isinstance(pid, int) or pid <= 1:
        raise ValueError("대기 PID는 1보다 큰 정수여야 합니다")
    if not Path("/proc/self/stat").exists():
        return _wait_portable(pid)
    process = Path("/proc") / str(pid)
    try:
        fields = (process / "stat").read_text().rsplit(")", 1)[1].split()
        before = fields[19]
        if fields[0] == "Z":
            print(f"이전 PID {pid}는 이미 종료됐습니다.", flush=True)
            return
        command = (process / "cmdline").read_bytes().replace(b"\0", b" ").decode()
        if process.stat().st_uid != os.getuid():
            raise ValueError("다른 사용자의 프로세스에는 대기하지 않습니다")
        if not _identified(command):
            raise ValueError("해당 PID는 handoff 실험 프로세스가 아닙니다")
        # pidfd_open is missing on some Python builds; fall back to polling /proc.
        descriptor = os.pidfd_open(pid) if hasattr(os, "pidfd_open") else None
    except (FileNotFoundError, ProcessLookupError):
        print(f"이전 PID {pid}는 이미 종료됐습니다.", flush=True)
        return
    try:
        try:
            after = _start_time(process)
        except FileNotFoundError:
            return
        if before != after:
            raise ValueError("대상 PID가 재사용됐습니다. 새 GPU 실행을 시작하지 않습니다")
        print(f"이전 실험 PID {pid} 종료 대기: {command}", flush=True)
        if descriptor is not None:
            while not select.select([descriptor], [], [], 30)[0]:
                print(f"PID {pid} 실행 중 — 새 GPU 작업은 대기 중입니다.", flush=True)
        else:
            last_notice = time.monotonic()
            while True:
                try:
                    fields = (process / "stat").read_text().rsplit(")", 1)[1].split()
                except (FileNotFoundError, ProcessLookupError):
                    break
                # A zombie has exited; a different start time means the PID was reused.
                if fields[19] != before:
                    raise ValueError("대상 PID가 재사용됐습니다. 새 GPU 실행을 시작하지 않습니다")
                if fields[0] == "Z":
                    break
                if time.monotonic() - last_notice >= 30:
                    print(f"PID {pid} 실행 중 — 새 GPU 작업은 대기 중입니다.", flush=True)
                    last_notice = time.monotonic()
                time.sleep(0.5)
    finally:
        if descriptor is not None:
            os.close(descriptor)
    print(f"이전 실험 PID {pid} 종료 확인. 새 실험을 시작합니다.", flush=True)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("사용법: wait_for_run.py PID")
    wait_for_run(int(sys.argv[1]))
