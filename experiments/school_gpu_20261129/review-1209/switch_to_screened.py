"""Stop the original-prefix review run right after its next saved row, then start the screened run (12/10).

    python review-1209/switch_to_screened.py <launch.sh pid> <review_continue.py pid>

The launch loop is stopped first so nothing restarts review_continue.py. The worker is stopped as soon
as its next row is saved, so at most a few seconds of a new request are lost. Saved rows stay as they are.
The screened run then starts with the worker's own environment.
"""
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

R = Path(__file__).resolve().parent
V7 = R.parent
PY = '/home/work/urp-trade-off/reasoning-handoff/.venv-cu128/bin/python'
LIB = str(V7.parent/'offline-boundary-timing-1127'/'source'/'src')
(R/'screened').mkdir(exist_ok=True)
LOG = open(R/'screened'/'switch.log', 'a')


def say(*parts):
    print(time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), *parts, file=LOG, flush=True)


def alive(pid):
    try:
        with open('/proc/%d/status' % pid) as f:
            return not any(line.startswith('State:') and 'Z' in line.split()[1] for line in f)
    except FileNotFoundError:
        return False


def cmdline(pid):
    with open('/proc/%d/cmdline' % pid, 'rb') as f:
        return f.read().replace(b'\0', b' ').decode(errors='replace')


def rows():
    return sum(1 for n in os.listdir(R/'results') if n.endswith('.json.gz') and not n.startswith('.'))


def stop(pid, grace):
    os.kill(pid, signal.SIGTERM)
    for _ in range(int(grace*2)):
        if not alive(pid):
            return
        time.sleep(0.5)
    os.kill(pid, signal.SIGKILL)
    while alive(pid):
        time.sleep(0.5)


def main(launch, worker):
    assert 'launch.sh' in cmdline(launch) and 'review_continue.py' in cmdline(worker), 'unexpected processes'
    with open('/proc/%d/environ' % worker, 'rb') as f:
        env = dict(x.split('=', 1) for x in f.read().decode(errors='replace').split('\0') if '=' in x)
    env.setdefault('PYTHONPATH', LIB)
    env.setdefault('URP_FOLLOWUP_LIBRARY', LIB)
    stop(launch, 10)
    say('launch loop stopped', launch)
    start = rows()
    say('waiting for the next saved row; saved rows', start)
    while rows() == start and alive(worker):
        time.sleep(1)
    stop(worker, 60)
    saved = rows()
    say('worker stopped', worker, 'saved rows', saved)
    note = dict(stopped_at=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), rows_saved=saved, worker_pid=worker,
                reason='user chose to run the answer-screened (정답 노출 전) cells first (12/10); '
                       'the remaining original prefixes run last in review_screened.py',
                next='review_screened.py run')
    (R/'stopped-by-user-20261210.json').write_text(json.dumps(note, ensure_ascii=False, indent=1))
    status = json.loads((R/'status.json').read_text())
    (R/'status.json').write_text(json.dumps(dict(status, state='stopped_by_user', stopped_at=note['stopped_at']),
                                            ensure_ascii=False))
    time.sleep(5)
    out = open(R/'screened'/'run.log', 'a')
    p = subprocess.Popen([PY, str(R/'review_screened.py'), 'run'], cwd=str(V7), env=env, stdout=out,
                         stderr=subprocess.STDOUT, start_new_session=True)
    say('screened run started', p.pid)


if __name__ == '__main__':
    main(int(sys.argv[1]), int(sys.argv[2]))
