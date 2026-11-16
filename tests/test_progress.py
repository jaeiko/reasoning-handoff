from pathlib import Path
import json
import os
import signal
import subprocess
import sys
import time
import zipfile

from handoff.core import atomic_json
from handoff.progress import mark_launch, sidecar, snapshot


def evidence(directory):
    atomic_json(directory / "manifest.json", {"fingerprint": "run"})
    atomic_json(directory / "plan.json", {
        "fingerprint": "run", "cases": {"case1": {"condition": "handoff"}},
    })
    atomic_json(directory / "records/case1.json", {"status": "completed"})
    atomic_json(directory / "audit.json", {
        "fingerprint": "run", "ok": True, "complete": True, "integrity_ok": True,
        "actual_records": 1, "expected_records": 1,
    })
    atomic_json(directory / "run_status.json", {"exit_code": 0})


def archive(directory):
    with zipfile.ZipFile(sidecar(directory, ".zip"), mode="w") as bundle:
        for path in directory.rglob("*.json"):
            bundle.write(path, path.relative_to(directory.parent))


def test_progress_checks_audited_records_and_archive_content(tmp_path):
    run = tmp_path / "pilot"
    evidence(run)
    assert snapshot(run)["state"] == "exit_unrecorded"
    archive(run)
    assert snapshot(run)["archive"] == "verified"  # Historical archives still work.
    mark_launch(run, "finished", "all", os.getpid(), 0, True)
    assert snapshot(run)["state"] == "completed"
    sidecar(run, ".zip").write_bytes(b"partial archive")
    result = snapshot(run)
    assert result["state"] == "failed" and result["archive"] == "failed"
    archive(run)
    atomic_json(run / "records/case1.json", {"status": "modified"})
    assert snapshot(run)["state"] == "failed"  # Valid CRCs on a stale archive are insufficient.
    (run / "records/case1.json").unlink()
    assert snapshot(run)["state"] == "incomplete"


def test_archive_failure_and_missing_exit_are_distinguished(tmp_path, monkeypatch):
    run = tmp_path / "pilot"
    evidence(run)
    archive(run)
    mark_launch(run, "archive", "all", os.getpid())
    monkeypatch.setattr("handoff.progress.launcher_alive", lambda launch: True)
    assert snapshot(run)["state"] == "running"  # ZIP exists but publishing has not finished.
    monkeypatch.setattr("handoff.progress.launcher_alive", lambda launch: False)
    assert snapshot(run)["state"] == "exit_unrecorded"
    mark_launch(run, "finished", "all", os.getpid(), 1, False)
    assert snapshot(run)["state"] == "failed"
    assert snapshot(run)["archive"] == "failed"


def test_last_request_and_save_events_survive_a_partial_log_line(tmp_path):
    run = tmp_path / "pilot"
    evidence(run)
    events = run / "logs/events.jsonl"
    events.parent.mkdir()
    request = {"event": "request_started", "timestamp_utc": "now", "key": ["handoff", "i"]}
    saved = {"event": "case_saved", "timestamp_utc": "later", "key": ["handoff", "i"]}
    events.write_text(
        "".join(json.dumps({"fingerprint": "run", **row}) + "\n" for row in [request, saved])
        + '{"event":',
        encoding="utf-8",
    )
    result = snapshot(run)
    assert result["phase"] == "case_saved/handoff"
    assert result["last_request"]["timestamp_utc"] == "now"
    assert result["last_save"]["timestamp_utc"] == "later"


def test_watcher_before_launch_leaves_run_path_free_and_interrupt_is_local(tmp_path):
    run = tmp_path / "new-pilot"
    worker = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(30)"], start_new_session=True
    )
    watcher = subprocess.Popen(
        [sys.executable, "-m", "handoff.progress", "watch", str(run), "--interval", "0.02"],
        env={**os.environ, "PYTHONPATH": str(Path(__file__).parents[1] / "src")},
        stdout=subprocess.DEVNULL,
    )
    try:
        deadline = time.monotonic() + 5
        while not sidecar(run, ".progress.txt").is_file() and time.monotonic() < deadline:
            time.sleep(0.02)
        assert not run.exists()
        assert json.loads(sidecar(run, ".progress.json").read_text())["state"] == "waiting_for_launch"
        assert "waiting_for_launch" in sidecar(run, ".progress.txt").read_text()
        watcher.send_signal(signal.SIGINT)
        assert watcher.wait(timeout=5) == 130
        assert worker.poll() is None
    finally:
        for process in (watcher, worker):
            if process.poll() is None:
                process.terminate()
                process.wait(timeout=5)
