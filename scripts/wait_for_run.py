#!/usr/bin/env python3
"""Wait for one identified Backend.AI experiment process without sending signals."""

from __future__ import annotations

import os
from pathlib import Path
import select
import sys
import time


def _start_time(process):
    return (process / "stat").read_text().rsplit(")", 1)[1].split()[19]


def wait_for_run(pid):
    if isinstance(pid, bool) or not isinstance(pid, int) or pid <= 1:
        raise ValueError("대기 PID는 1보다 큰 정수여야 합니다")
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
        if not (
            "run_backendai_smoke_v2.sh" in command
            or ("handoff.cli" in command and " run " in " " + command + " ")
        ):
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
                if fields[0] == "Z" or fields[19] != before:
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
