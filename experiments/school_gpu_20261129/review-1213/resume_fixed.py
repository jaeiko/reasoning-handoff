"""Finish fixed_receiver_on (plain continuation, receiver thinking on) from where it stopped on 12/9.

On the school server the supervisor ran this phase as

    python -u b-only-1130-v1/b_only_run.py phase fixed_receiver_on        (cwd: b-only-1130-v1)

while it held priority.lock, the study's worker.lock and the shared GPU lock, with the environment that
priority_queue.run() gives its phases. The user stopped it on 12/9 after 1,134 of 1,400 rows (AIME 420,
MMLU-Pro 51 of the 70 items).

This starts that one command again, under the same three locks and the same environment, and nothing else:
the supervisor's later stages (ten steps, their continuation, the judge) are not started. Rows that are in
the store are read back by Study.receive, so only the MMLU-Pro items without rows generate. A lock that
someone else holds stops this at once; it never waits and never runs beside another job.

    python -u review-1213/resume_fixed.py
"""
import fcntl
import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
ROOT = STUDY.parent
SCHOOL = ROOT/'b-only-1130-v1'
QUEUE = STUDY/'priority-1129'
LEGACY = ROOT/'offline-boundary-timing-1127'/'source'
GPU_LOCK = Path('/home/work/urp-trade-off/reasoning-handoff/runs/.controlled-pilot.lock')
PHASE = 'fixed_receiver_on'
ROWS = 1400


def environment():
    """What priority_queue.run() passes to a phase."""
    env = os.environ | json.loads((ROOT/'gpu_environment.json').read_bytes())
    env['PYTHONPATH'] = str(LEGACY/'src')
    env['URP_FOLLOWUP_LIBRARY'] = env['PYTHONPATH']
    return env


def status():
    path = QUEUE/'stages'/PHASE/'status.json'
    return json.loads(path.read_bytes()) if path.is_file() else {}


def complete(state):
    return bool(state.get('finished')) and state.get('rows') == ROWS


def main(run=subprocess.run):
    before = status()
    if complete(before):
        print('already finished:', PHASE, flush=True)
        return 0
    with (QUEUE/'priority.lock').open('a') as exclusive, (STUDY/'worker.lock').open('a') as worker, \
            GPU_LOCK.open('a') as gpu:
        for lock in (exclusive, worker, gpu):
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        print('resuming', PHASE, 'at', before.get('rows'), 'rows', flush=True)
        code = run([sys.executable, '-u', str(SCHOOL/'b_only_run.py'), 'phase', PHASE], cwd=SCHOOL,
                   env=environment(), stdin=subprocess.DEVNULL).returncode
    after = status()
    print('exit', code, 'rows', after.get('rows'), 'finished', after.get('finished'), flush=True)
    return code or (0 if complete(after) else 1)


if __name__ == '__main__':
    sys.exit(main())
