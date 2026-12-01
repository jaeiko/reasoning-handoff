"""Install the next-stage interval measurements without touching the running GPU process."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
FILES = ("offline_intervals.py", "offline_interval_report.py")
PRIOR_WORKER = "875980aba30fc346c5e2751c6f2a344ff724620b515a0e0be52ec5b34eaf6d66"
AT = "    orig=audit.study.Study.write_progress"
HOOK = """    if phase in ('offline_timed','fixed_receiver_on'):
        from offline_intervals import install as install_offline_intervals
        install_offline_intervals(audit, reports)
"""


def h(data):
    return hashlib.sha256(data).hexdigest()


def read(p):
    return json.loads(p.read_bytes())


def put(p, data):
    p.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=p.parent, delete=False) as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
        tmp = f.name
    os.chmod(tmp, 0o644)
    os.replace(tmp, p)


def encoded(obj):
    return (json.dumps(obj, ensure_ascii=False, indent=2)+"\n").encode()


def activate(base):
    a = base/"paired-dispatch-1130-r1"
    b = base/"b-only-1130-v1"
    backup = base/"offline-intervals-1201-v1"
    backup.mkdir(exist_ok=True)
    sys.path.insert(0, str(a))
    from deployment import verify
    with (backup/"install.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        pworker, prelease = a/"worker.py", a/"release.json"
        status = read(b/"status.json")
        os.kill(status["pid"], 0)
        release = verify()
        hashes = {name:h((HERE/name).read_bytes()) for name in FILES}
        if all(release["overlay"].get(n)==v for n,v in hashes.items()) and HOOK in pworker.read_text():
            return read(backup/"activation.json")
        if status["stage"] != "aime_wall_all" or status["state"] != "running":
            raise RuntimeError("school queue is no longer at the preceding online timing stage")
        if h(pworker.read_bytes()) != PRIOR_WORKER or pworker.read_text().count(AT)!=1:
            raise RuntimeError("offline entry point differs from reviewed release")
        qplan = read(b/"protocol.json")["plan"]
        if qplan["receiver_slots"]["offline_timed"] != 800 or qplan["immediate"]!=["off_B"] or qplan["continuation"]!=["on"]:
            raise RuntimeError("different school reservation")
        if any((base/"bidirectional-followup-integrity-v7"/"stages"/"offline_timed").glob("paired-results.csv")):
            raise RuntimeError("offline trials have started")
        rawworker, rawrelease = pworker.read_bytes(), prelease.read_bytes()
        changed = rawworker.decode().replace(AT,HOOK+AT).encode()
        compile(changed, str(pworker), "exec")
        for name in FILES:
            compile((HERE/name).read_bytes(), name, "exec")
            if (a/name).exists():
                raise RuntimeError("an unregistered overlay module already exists")
        for name, data in (("original-worker.py",rawworker),("original-release.json",rawrelease)):
            if (backup/name).exists() and (backup/name).read_bytes()!=data:
                raise RuntimeError("a prior backup differs")
            put(backup/name,data)
        added = []
        try:
            for name in FILES:
                put(a/name,(HERE/name).read_bytes())
                added.append(a/name)
            put(pworker, changed)
            release["overlay"].update(hashes, **{"worker.py":h(changed)})
            put(prelease,encoded(release))
            verify()
            # Run the actual B-only scheduler's verification and instantiate the deployed hook without loading GPUs.
            subprocess.run([sys.executable,str(b/"b_only_run.py"),"check"],cwd=b,check=True)
            sys.path.insert(0,str(b))
            import b_only_run
            audit, _, _ = b_only_run.bind()
            import records_report, future_checks, offline_intervals
            audit.install()
            future_checks.install(audit, records_report)
            offline_intervals.install(audit, records_report)
            assert audit.study.Study.receive._offline_intervals
            afterwards = read(b/"status.json")
            if status["pid"] != afterwards["pid"] or afterwards["stage"] != "aime_wall_all":
                raise RuntimeError("active process or phase changed")
            record = dict(state="installed", at=audit.study.now(), pid=afterwards["pid"],
                          preceding=afterwards["stage"], phases=list(offline_intervals.PHASES),
                          ratios=list(offline_intervals.RATIOS), base_reservation=qplan["receiver_slots"],
                          parent_release=h(rawrelease), active_release=h(prelease.read_bytes()),
                          worker=h(changed), files=hashes, preflight="verified")
            put(backup/"activation.json",encoded(record))
            return record
        except BaseException:
            put(pworker, rawworker)
            put(prelease, rawrelease)
            for f in added:
                f.unlink(missing_ok=True)
            verify()
            raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("queue_root",type=Path)
    print(json.dumps(activate(parser.parse_args().queue_root),indent=2))
