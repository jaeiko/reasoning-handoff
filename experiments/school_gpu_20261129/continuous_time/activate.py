"""Replace only the identified AIME scheduler, just after a new atomic result is saved."""

import fcntl
import json
import os
import signal
import subprocess
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
AUDIT = HERE.parent / "paired-dispatch-1130-r1"
sys.path.insert(0, str(AUDIT))
from deployment import N, Q, verify  # noqa: E402 (school release paths must be bound before import)
from safe_switch import argv, raw_file, write  # noqa: E402 (school release paths must be bound before import)


def update(state, **other):
    write(HERE / "activation-status.json", dict(state=state, at=time.time(), **other))
    print(state, other, flush=True)


def owners():
    status = json.loads((Q / "status.json").read_bytes())
    pid = status["pid"]
    if (
        status.get("stage") != "aime_online"
        or status.get("state") != "running"
        or argv(pid)[1:] != ["-u", str(AUDIT / "school_supervisor.py")]
        or (Path("/proc") / str(pid) / "cwd").resolve() != Q
    ):
        raise RuntimeError("the original AIME supervisor is not the current owner")
    child = []
    for word in (Path("/proc") / str(pid) / "task" / str(pid) / "children").read_text().split():
        kid = int(word)
        if argv(kid)[1:] == ["-u", str(AUDIT / "worker.py"), "aime_online"]:
            child.append(kid)
    if len(child) != 1:
        raise RuntimeError("expected one child for the AIME stage")
    return pid, child[0]


def start(script, python, env):
    with (Q / "queue.log").open("a") as log:
        return subprocess.Popen(
            [python, "-u", str(script)],
            cwd=Q,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )


def activate():
    verify()
    pid, kid = owners()
    python = argv(kid)[0]
    env_data = (Path("/proc") / str(kid) / "environ").read_bytes().split(b"\0")
    env = {k.decode(): v.decode() for k, v in (x.split(b"=", 1) for x in env_data if b"=" in x)}
    subprocess.run([python, str(HERE / "measure.py"), "check"], cwd=HERE, env=env, check=True)
    folder = AUDIT / "pairs"
    prior = set(folder.glob("*.json"))
    update("waiting_for_next_saved_pair", supervisor=pid, worker=kid, original_pairs=len(prior))
    while True:
        if owners() != (pid, kid):
            raise RuntimeError("queue ownership changed while waiting")
        new = set(folder.glob("*.json")) - prior
        if new:
            break
        time.sleep(0.15)
    stopped = []
    retired = False
    proc = None
    try:
        for p in (pid, kid):
            os.kill(p, signal.SIGSTOP)
            stopped.append(p)
        if owners() != (pid, kid):
            raise RuntimeError("queue identity changed")
        for path in new:
            pair = json.loads(path.read_bytes())
            raw = N / "results" / (path.stem + ".json.gz")
            if raw_file(raw)["record_digest"] != pair["original_record"]:
                raise RuntimeError("the completed receiver response is not durable")
        update("saved_before_switch", preserved=len(prior), new=[x.name for x in new])
        for p in (kid, pid):
            os.kill(p, signal.SIGTERM)
        retired = True
        for p in (kid, pid):
            os.kill(p, signal.SIGCONT)
        for _ in range(600):
            if not any(argv(p) not in ([], [""]) for p in (pid, kid)):
                break
            time.sleep(0.1)
        else:
            raise RuntimeError("original job still owns the device")
        proc = start(HERE / "supervisor.py", python, env)
        for _ in range(1800):
            if proc.poll() is not None:
                raise RuntimeError("new scheduler exited")
            st = json.loads((Q / "status.json").read_bytes())
            if st.get("pid") == proc.pid and st.get("stage") in (
                "aime_wall_pilot",
                "aime_online",
                "aime_preanswer_replay",
            ):
                update(
                    "active", supervisor=proc.pid, original_pairs=len(prior), saved_pairs=len(new)
                )
                return
            time.sleep(0.2)
        raise RuntimeError("new supervisor is alive but its first stage is unconfirmed")
    except BaseException:
        if not retired:
            for p in stopped:
                try:
                    os.kill(p, signal.SIGCONT)
                except ProcessLookupError:
                    pass
        elif not any(argv(p) not in ([], [""]) for p in (pid, kid)) and (
            proc is None or proc.poll() is not None
        ):
            p = start(AUDIT / "school_supervisor.py", python, env)
            update("original_queue_restored", supervisor=p.pid)
        raise


if __name__ == "__main__":
    with (HERE / "activation.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            activate()
        except BaseException:
            write(
                HERE / "activation-error.json", dict(at=time.time(), error=traceback.format_exc())
            )
            raise
