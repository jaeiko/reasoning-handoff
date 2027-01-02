"""After the GPU queue: re-ask the answers left inside the thinking, then finish the saved judge (set up 1/2).

Started once and left to run by itself. It waits until the small-receiver test (small_receivers_queue.sh, the
last job of the current queue) has ended on both cards and the cards are empty, then runs one job per card:

  1. close_replay.py run qwen3_4b | qwen3_8b  the 137 steps-v6 requests that ended inside the thinking
  2. close_followup.py run followup-1227 <model>, then followup-more-1227 <model>  the same for those stores;
     followup-more-1227 only once both of its models ended (completed, or completed_with_failures)
  3. reports, each on its own, so a failing one stops nothing: close_replay.py report, close_followup.py report
     for each store, small_receivers.py report, followup_more_report.py <store> for each store (it scores with
     the closed answers, so it comes after close_followup)
  4. the saved judge (1,833 of 3,276 conditions done): the steps of priority-1129/priority_queue.py run() after
     its phases: verify the saved outputs, judge_entry.py run, audit, verify again. The rest of that queue is
     not run: its ten-step phase was replaced by steps-v6.

4B runs on card 0 and 8B on card 1 (each script picks the card by model), so the two models of one step run
at once and no card ever holds two jobs. A run whose status is not 'completed' is run once more; saved records
are skipped. The judge is tried three times, as priority_queue.py did.

    python -u review-1213/after_queue.py check     # no model, nothing written: what the chain would do now
    python -u review-1213/after_queue.py run       # wait, then run; once, in the background

To stop it, create review-1213/after-queue/stop: the chain ends before its next step; a running step ends on
its own. State: after-queue/status.json; every step writes after-queue/<step>.log.
"""
import argparse
import datetime as dt
import fcntl
import json
import os
import subprocess
import sys
import time
import traceback
from importlib import metadata
from pathlib import Path

HERE = Path(__file__).resolve().parent
V7 = HERE.parent
PRIORITY = V7/'priority-1129'
OUT = HERE/'after-queue'
STOP = OUT/'stop'
MODELS = ('qwen3_4b', 'qwen3_8b')
STORES = ('followup-1227', 'followup-more-1227')
WAIT_FOR = (94317, 94318, 121786, 121788)  # followup_queue_more.sh, then small_receivers_queue.sh (one per card)
IDLE_MIB = 1000  # a card with less memory in use than this holds no model
POLL = 600
JUDGE_CASES = 3276


def now():
    return dt.datetime.now(dt.UTC).isoformat(timespec='seconds')


def read(path):
    return json.loads(Path(path).read_text())


def atomic(path, value):
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=1))
    os.replace(tmp, path)


class Chain:
    def __init__(self, out=OUT):
        self.out = out
        self.status = dict(state='starting', pid=os.getpid(), started=now(), steps={})

    def note(self, **fields):
        self.status.update(fields, at=now())
        atomic(self.out/'status.json', self.status)

    def step(self, name, **fields):
        self.status['steps'].setdefault(name, {}).update(fields, at=now())
        self.note(step=name)

    def stopped(self):
        if STOP.exists():
            self.note(state='stopped', reason='stop file')
            return True
        return False


def started_at(pid):
    """The start time of a process (clock ticks since boot), or None once it is gone."""
    try:
        return Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()[19]
    except (OSError, IndexError):
        return None


def cards():
    """Memory in use on each card, in MiB."""
    out = subprocess.run(['nvidia-smi', '--query-gpu=index,memory.used', '--format=csv,noheader,nounits'],
                         capture_output=True, text=True, check=True).stdout
    return {int(i): int(m) for i, m in (line.split(',') for line in out.strip().splitlines())}


def environment():
    env = dict(os.environ)
    env.pop('CUDA_VISIBLE_DEVICES', None)  # the scripts choose the card by model
    env['HF_HUB_OFFLINE'] = '1'
    return env


def launch(chain, name, argv, cwd, env):
    with (chain.out/(name + '.log')).open('a') as log:
        log.write(f'\n== {now()} {" ".join(map(str, argv[1:]))}\n')
        log.flush()
        return subprocess.Popen(argv, cwd=cwd, env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)


def state_of(root):
    path = root/'status.json'
    return read(path).get('state') if path.exists() else None


def per_card(chain, name, script, args, roots, tries=2):
    """Run one script for both models at once, once more for a model whose status is not 'completed'."""
    env, left = environment(), list(MODELS)
    for attempt in range(1, tries + 1):
        if chain.stopped():
            return False
        chain.step(name, state='running', attempt=attempt, models=left)
        procs = {m: launch(chain, f'{name}-{m}', [sys.executable, '-u', str(HERE/script), *args, m], V7, env)
                 for m in left}
        codes = {m: p.wait() for m, p in procs.items()}
        states = {m: state_of(roots[m]) for m in left}
        chain.step(name, exit=codes, states=states)
        left = [m for m in left if codes[m] != 0 or states[m] != 'completed']
        if not left:
            chain.step(name, state='completed')
            return True
    chain.step(name, state='incomplete', left=left)
    return False


def once(chain, name, argv):
    """A step that needs no card; its failure is noted and nothing else."""
    if chain.stopped():
        return False
    chain.step(name, state='running')
    code = launch(chain, name, argv, V7, environment()).wait()
    chain.step(name, state='completed' if code == 0 else 'failed', exit=code)
    return code == 0


def wait_for_cards(chain, watched, poll=POLL):
    """Until every watched process is gone and both cards have been empty at two looks a poll apart."""
    empty = 0
    while True:
        if chain.stopped():
            return False
        alive = [pid for pid, start in watched.items() if start is not None and started_at(pid) == start]
        try:
            used = cards()
        except (OSError, subprocess.CalledProcessError, ValueError) as error:
            used = dict(error=repr(error)[:200])
        empty = empty + 1 if not alive and 'error' not in used and all(m < IDLE_MIB for m in used.values()) else 0
        chain.note(state='waiting', waiting_for=alive, memory_mib=used)
        if empty >= 2:
            return True
        time.sleep(poll)


def installed(name):
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def lock_file():
    return Path(read(PRIORITY/'saved-judge'/'checkpoint.json')['directory']).parent/'.controlled-pilot.lock'


def lock_holders():
    """The processes of this machine that hold the shared GPU lock: [(pid, 'READ' or 'WRITE')]."""
    inode = lock_file().stat().st_ino
    out = []
    for line in Path('/proc/locks').read_text().splitlines():
        parts = line.split()
        if len(parts) > 5 and parts[1] == 'FLOCK' and parts[5].rsplit(':', 1)[-1] == str(inode):
            out.append((int(parts[4]), parts[3]))
    return out


def judge_plan():
    """The saved judge as priority_queue.py left it, checked without writing anything."""
    sys.path.insert(0, str(PRIORITY))
    import checkpoint
    settings = read(V7/'settings.json')
    judge = Path(settings['judge_checkout'])
    main = Path(read(PRIORITY/'saved-judge'/'checkpoint.json')['directory'])
    protocol = read(main/'protocol.json')
    head = subprocess.run(['git', '-C', str(judge), 'rev-parse', 'HEAD'], capture_output=True, text=True, check=False).stdout.strip()
    checks = dict(checkout_at_pin=head == protocol['commit'], cases=len(protocol['cases']) == JUDGE_CASES)
    recorded = read(main/'environment.json')['runtime']['packages']
    checks['same_packages'] = all(installed(n) == v for n, v in recorded.items())
    snap = checkpoint.verify(main, PRIORITY/'saved-judge')  # raises if a saved output changed
    done = len(list((main/'records').glob('*.json')))
    return dict(checkpoint=checkpoint, judge=judge, main=main, checks=checks, saved=snap['records'], done=done,
                complete=(main/'complete.json').exists())


def gpu_lock_free():
    with lock_file().open('a+') as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return False
        fcntl.flock(f, fcntl.LOCK_UN)
        return True


def judge(chain, poll=POLL):
    """priority_queue.py run(), from 'verify(base.MAIN,SAVED)' after the phases to its end."""
    name = 'judge'
    if chain.stopped():
        return False
    plan = judge_plan()
    chain.step(name, state='checked', checks=plan['checks'], done=plan['done'], saved=plan['saved'])
    if not all(plan['checks'].values()):
        chain.step(name, state='refused', reason='the judge is not as it was paused')
        return False
    ck, main, saved = plan['checkpoint'], plan['main'], PRIORITY/'saved-judge'
    ck.finish_pause(main, saved)  # as pause_at_boundary(): the deferred partial case stays aside
    ck.verify(main, saved)
    env = environment() | read(V7.parent/'gpu_environment.json')
    env['PYTHONPATH'] = env['URP_FOLLOWUP_LIBRARY'] = str(V7.parent/'offline-boundary-timing-1127'/'source'/'src')
    env['PYTHONPATH'] = str(plan['judge']/'src')
    while not gpu_lock_free():  # the judge takes the shared GPU lock itself and gives up if it is held
        chain.step(name, state='waiting_for_gpu_lock')
        if chain.stopped():
            return False
        time.sleep(poll)
    if not plan['complete']:
        for attempt in (1, 2, 3):
            chain.step(name, state='running', attempt=attempt)
            argv = [sys.executable, '-u', str(PRIORITY/'judge_entry.py'), 'run', str(main)]
            code = launch(chain, name, argv, plan['judge'], env).wait()
            chain.step(name, exit=code)
            if code == 0:
                break
            if attempt < 3:
                time.sleep(30)
        else:
            chain.step(name, state='failed', reason='failed after three attempts')
            return False
    complete = main/'complete.json'
    if not complete.exists() or read(complete)['records'] != JUDGE_CASES:
        chain.step(name, state='failed', reason='judge did not finish all conditions')
        return False
    chain.step(name, state='auditing')
    argv = [sys.executable, '-u', '-m', 'handoff.finishable_study', 'audit', str(main)]
    code = launch(chain, name + '-audit', argv, plan['judge'], env).wait()
    audited = (main/'audit.json').exists() and read(main/'audit.json')['records'] == JUDGE_CASES
    ck.verify(main, saved)
    chain.step(name, state='completed' if code == 0 and audited else 'audit_failed', audit_exit=code)
    return code == 0 and audited


def followup_more_done():
    """Both models of followup-more-1227 ended; close_followup reads only saved records, so failures may remain."""
    return all(state_of(HERE/'followup-more-1227'/m) in ('completed', 'completed_with_failures') for m in MODELS)


def run(chain, watched):
    if not wait_for_cards(chain, watched):
        return
    chain.note(state='running')
    per_card(chain, 'close-replay', 'close_replay.py', ['run'], {m: HERE/'steps-v6-close'/m for m in MODELS})
    stores = [s for s in STORES if s != 'followup-more-1227' or followup_more_done()]
    if 'followup-more-1227' not in stores:
        chain.step('close-followup-more-1227', state='skipped', reason='followup-more-1227 did not end')
    for store in stores:
        per_card(chain, f'close-{store}', 'close_followup.py', ['run', store],
                 {m: HERE/f'{store}-close'/m for m in MODELS})
    py = [sys.executable, '-u']
    once(chain, 'report-close-replay', py + [str(HERE/'close_replay.py'), 'report'])
    for store in stores:
        once(chain, f'report-{store}', py + [str(HERE/'close_followup.py'), 'report', store])
    once(chain, 'report-small-receivers', py + [str(HERE/'small_receivers.py'), 'report'])
    for store in stores:  # scores with the closed answers, so after close_followup
        if (HERE/'followup_more_report.py').exists():
            once(chain, f'summary-{store}', py + [str(HERE/'followup_more_report.py'), store])
        else:
            chain.step(f'summary-{store}', state='skipped', reason='followup_more_report.py is not there')
    if judge(chain):
        chain.note(state='completed')
    elif chain.status.get('state') != 'stopped':
        chain.note(state='judge_not_completed')


def check():
    """What the chain would meet now, without a model and without writing anything."""
    out = dict(waiting_for={pid: started_at(pid) is not None for pid in WAIT_FOR}, memory_mib=cards(),
               followup_more_completed=followup_more_done(), stop_file=STOP.exists())
    scripts = ['close_replay.py', 'close_followup.py', 'small_receivers.py', 'followup_more_report.py']
    out['scripts'] = {s: (HERE/s).exists() for s in scripts}
    plan = judge_plan()
    out['judge'] = dict(checks=plan['checks'], done=plan['done'], saved_verified=plan['saved'],
                        complete=plan['complete'], lock_free_now=gpu_lock_free(), lock_holders=lock_holders())
    out['stores'] = {f'{s}/{m}': state_of(HERE/s/m) for s in ('steps-v6-close', 'followup-1227-close',
                                                             'followup-more-1227-close', 'followup-more-1227')
                     for m in MODELS}
    print(json.dumps(out, ensure_ascii=False, indent=1))


def main():
    OUT.mkdir(exist_ok=True)
    with (OUT/'chain.lock').open('a') as single:
        fcntl.flock(single, fcntl.LOCK_EX | fcntl.LOCK_NB)  # one chain at a time
        chain = Chain()
        chain.note(state='starting', waiting_for=list(WAIT_FOR))
        try:
            run(chain, {pid: started_at(pid) for pid in WAIT_FOR})
        except BaseException as error:
            chain.note(state='failed', error=repr(error)[:500], detail=traceback.format_exc()[-3000:])
            raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['check', 'run'])
    if parser.parse_args().action == 'check':
        check()
    else:
        main()
