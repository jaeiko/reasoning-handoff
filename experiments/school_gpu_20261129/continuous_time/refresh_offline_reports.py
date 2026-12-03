"""Refresh the active offline report from saved records without rerunning a model."""
import argparse
import csv
import fcntl
import io
from pathlib import Path
import sys
import tempfile
import time
from types import SimpleNamespace

from activate_offline_intervals import encoded, put, read
from offline_interval_report import install_report
from receiver_self_ratio import export as export_self_comparison


PHASE = "offline_timed"
REPORTS = ("offline-boundary-items.csv", "offline-boundary-summary.csv",
           "receiver-own-ratio-items.csv", "receiver-own-ratio-summary.csv")


def refresh(audit, view, complete=False):
    original = audit.ROOT / "reports" / PHASE
    items = original / "items.csv"
    snapshot = items.read_bytes()
    rows = list(csv.DictReader(io.StringIO(snapshot.decode("utf-8-sig"))))
    keys = {(v["item"], v["seed"], v["provider"], v["receiver"], v["level"], v["arm"]) for v in rows}
    audit.require(len(keys) == len(rows) and (not complete or len(rows) == 800),
                  "incomplete or duplicated offline cohort")
    with tempfile.TemporaryDirectory(dir=view) as work:
        scratch = Path(work)
        folder = scratch / "reports" / PHASE
        put(folder / "items.csv", snapshot)
        source = SimpleNamespace(ROOT=scratch, N=audit.N, leaf=audit.leaf, past=audit.past, require=audit.require)
        reports = SimpleNamespace(export=lambda phase, strict: None)
        install_report(source, reports)
        reports.export(PHASE, strict=complete)
        export_self_comparison(audit, folder, complete)
        if snapshot != items.read_bytes():
            return None
        for name in REPORTS:
            data = (folder / name).read_bytes()
            put(view / name, data)
            if complete:
                put(original / name, data)
    info = dict(compared_conditions=len(keys), final=complete)
    put(view / "status.json", encoded(info))
    return info


def watch(root, view):
    sys.path.insert(0, str(root / "b-only-1130-v1"))
    import b_only_run
    audit, _, _ = b_only_run.bind()
    view.mkdir(parents=True, exist_ok=True)
    items = audit.ROOT / "reports" / PHASE / "items.csv"
    progress = audit.N / "stages" / PHASE / "status.json"
    scheduler = root / "b-only-1130-v1" / "status.json"
    previous = None
    with (view / "refresh.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        while True:
            queue = read(scheduler)
            status = read(progress)
            complete = status.get("finished") and queue.get("stage") != PHASE
            if items.is_file():
                stamp = items.stat().st_mtime_ns
                if stamp != previous or complete:
                    result = refresh(audit, view, complete=bool(complete))
                    if result is not None:
                        previous = stamp
                        if complete:
                            return
            if queue["state"] in ("failed", "incomplete"):
                raise RuntimeError("the queue stopped before the final offline report")
            time.sleep(45)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("queue_root", type=Path)
    parser.add_argument("report_directory", type=Path)
    args = parser.parse_args()
    watch(args.queue_root.resolve(), args.report_directory.resolve())
