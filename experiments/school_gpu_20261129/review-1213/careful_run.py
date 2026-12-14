"""A review before the receiver goes on, in the handoff format of gate_run.py (12/14).

Why this exists. gate_run.py continues a received reasoning with nothing added, and reads the receiver's
judgement from one token. The user asked on 12/14 for the 4B->8B direction to be reviewed with more care than
8B->4B, because the 8B follows reasoning of the 4B that is wrong, and decided to stop the 8B receiver of
gate_run.py and to run 4B->8B again from the start with the review prompt.

The review prompts of 12/9 to 12/12 were all sent with the line break of the pinned prompt after the cue.
The user's wording as it stands (calibrate_review.py, candidate `user`, ending in a full stop) then closed
the receiver's thinking with no token on 9 of 14 prefixes, which is the seam that gate_run.py removed on
12/13, so that wording was never measured. The cues that were run in full (review_v3, `first_restart`) ended
in added words that kept the receiver thinking and pointed it at the problem statement.

What is generated here, for one receiver model, item by item:

  alone     the receiver from the problem statement, unless gate_run.py's store has it already. It is the
            `alone` request of gate_run.py, written by its `generate` into its store under its key.
  reviewed  every unique received prefix, then the review cue, in the receiver's open thinking; the request
            ends at the last character of the cue (the `direct` seam). Thinking on, budget 'full', seed 17.

The cue is the user's wording of 12/9 and nothing else: check first whether the reasoning so far has been
heading in the right direction for the problem; if it is right, take it over as it is and continue from where
it stopped; if it is wrong, work out where it went wrong, redo the reasoning from there, and answer. It
differs by provider as the feedback asks: reasoning of the 4B "may contain a mistake", reasoning of the 8B is
checked "briefly; it is most likely right". `first` is the same wording with an ending the receiver has to go
on from (calibrate_review.py), kept here in case the receiver closes its thinking right after `user`.

A `reviewed` record differs from the `continued` record of gate_run.py for the same prefix by the cue only:
same prefixes (AIME 정답 노출 전, MMLU-Pro original cuts), same seed, budget and sampling. The records live
in their own folder, bound to a fingerprint that names the wording and the pinned files, gate_run.py included.

    python -u review-1213/careful_run.py check [--cue user]
    python -u review-1213/careful_run.py run qwen3_8b [--cue user] [--datasets aime2025 mmlupro] [--items 8 10]
                                                      [--store careful-user] [--alone run] [--tasks alone reviewed]
"""
import argparse
import fcntl
import json
import sys
import traceback
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import gate_run as gr

cal, rs, base, study = gr.cal, gr.rs, gr.base, gr.study
require, other = gr.require, gr.other
AIME, MMLU = gr.AIME, gr.MMLU
CUES = {'user': cal.BODY, 'first': cal._each(cal.FIRST)}  # name -> provider -> text after the received reasoning
TASKS = ('alone', 'reviewed')
PINNED = gr.PINNED + ('review-1213/gate_probe.py', 'review-1213/gate_run.py')
VERSION = 1  # raise it when `reviewed` or the choice of prefixes changes what a record means


def cue_digest(name):
    require(name in CUES, 'unknown cue ' + str(name))
    return study.digest(json.loads(json.dumps(CUES[name])))


def plan(name):
    """(plan, fingerprint) of the reviewed records of one cue."""
    p = dict(version=VERSION, cue=name, wording=CUES[name], wording_digest=cue_digest(name),
             design='the review cue after the received reasoning, in the open thinking of the receiver; the '
                    'request ends at the last character of the cue',
             receiver="thinking on, budget 'full' (what is left of the context), seed 17, sampling of fixed_receiver_on",
             prefixes={AIME: '정답 노출 전 (review_screened.py)', MMLU: 'original cuts of fixed_receiver_on, all items'},
             requests='one per unique (receiver, prefix)', files={n: study.sha(HERE.parent/n) for n in PINNED})
    p = json.loads(json.dumps(p))
    return p, study.digest(p)


def folder_of(name):
    return HERE/('careful-' + name)


class Reviewed:
    """The reviewed records of one receiver under one cue."""

    def __init__(self, root, fingerprint):
        self.root = root
        self.files = study.Files(root, fingerprint)
        self.written_by = study.sha(Path(__file__).resolve())

    def read(self, key):
        return self.files.read('reviewed', key)

    def save(self, key, data):
        return self.files.save('reviewed', key, dict(data, written_by=self.written_by))


def records(home, receiver, name):
    """The reviewed records of one receiver; the folder keeps the plan it was started with."""
    p, fingerprint = plan(name)
    manifest = home/'protocol.json'
    if manifest.exists():
        require(study.read_json(manifest)['fingerprint'] == fingerprint,
                'the cue or the pinned files of this folder changed; use a new folder')
    else:
        home.mkdir(parents=True, exist_ok=True)
        study.atomic_json(manifest, dict(plan=p, fingerprint=fingerprint))
    return Reviewed(home/receiver, fingerprint)


def key_of(name, dataset, item_id, receiver, prefix_sha):
    return ('reviewed', name, cue_digest(name), dataset, item_id, receiver, prefix_sha, 17)


def reviewed(models, cfg, item, req, name):
    """One request: the received reasoning, the cue of its provider, and nothing after the cue."""
    cell = req['cell']
    provider, receiver = cell['provider'], req['key'][0]
    require(receiver == other(provider) and name in CUES, 'unknown cue or receiver')
    cue = CUES[name][provider]
    row = gr.generate(models, cfg, item, receiver, req['text'] + cue, None, 'direct')
    return dict(row, provider=provider, prefix_sha=req['key'][1], prefix_tokens=req['prefix_tokens'],
                cells=req['cells'], screening=cell['action'], received=req['seam'], prefix_tail=req['text'][-300:],
                cue=name, cue_text=cue)


def work(store, main, models, cfg, dataset, cells, receiver, name, only=None, load_seconds=None, tasks=TASKS):
    """What this receiver writes for one dataset, item by item; a saved record is not generated again.

    `main` is gate_run.py's store of the receiver, for the solo run. As in gate_run.work, a request that fails
    one of its checks is not saved and is listed in the status; several failures in a row stop the run.
    """
    require(bool(tasks) and all(t in TASKS for t in tasks), 'unknown task')
    items = gr.by_item(cells, receiver)
    require(only is None or all(i in items for i in only), 'unknown item')
    chosen = [i for i in items if only is None or i in only]
    made, failures, row_of_failures = Counter(), [], [0]

    def attempt(role, saved, build, save, item_id, task):
        if saved is not None:
            return
        gr.state(store.root, 'running', receiver=receiver, dataset=dataset, cue=name, item=item_id, task=task,
                 items_done=chosen.index(item_id), items=len(chosen), generated=dict(made), failures=failures,
                 load_seconds=load_seconds, only=only)
        try:
            save(build())
        except Exception as error:  # a failed check or a failed request; nothing is saved for it
            failures.append(dict(item=item_id, task=task, error=repr(error)[:300]))
            row_of_failures[0] += 1
            require(row_of_failures[0] < gr.MAX_FAILURES_IN_A_ROW,
                    'several requests failed in a row: ' + repr(error)[:300])
            return
        row_of_failures[0] = 0
        made[role] += 1

    for item_id in chosen:
        item, reqs = items[item_id]
        if 'alone' in tasks:
            solo = gr.keys_of(dataset, item_id, receiver)['alone']
            attempt('alone', main.read('alone', solo), lambda: gr.generate(models, cfg, item, receiver, ''),
                    lambda row: main.save('alone', solo, row), item_id, 'alone')
        for req in reqs if 'reviewed' in tasks else ():
            key = key_of(name, dataset, item_id, receiver, req['key'][1])
            attempt('reviewed', store.read(key), lambda: reviewed(models, cfg, item, req, name),
                    lambda row: store.save(key, row), item_id, 'reviewed ' + '+'.join(req['cells']))
    return dict(items=len(chosen), requests=sum(len(items[i][1]) for i in chosen), generated=dict(made),
                failures=failures)


def run(receiver, name='user', datasets=(AIME, MMLU), only=None, folder=None, alone=None, tasks=TASKS):
    require(receiver in study.MODEL_KEYS and bool(datasets) and all(d in (AIME, MMLU) for d in datasets),
            'unknown receiver or dataset')
    home, solo_home = folder or folder_of(name), alone or gr.STORE
    root, solo_root = home/receiver, solo_home/receiver
    for made in (root, solo_root):
        made.mkdir(parents=True, exist_ok=True)
    # its own lock, and the lock of gate_run.py's receiver: the solo records are written into that store
    with (root/'worker.lock').open('a') as single, (solo_root/'worker.lock').open('a') as shared:
        fcntl.flock(single, fcntl.LOCK_EX | fcntl.LOCK_NB)
        fcntl.flock(shared, fcntl.LOCK_EX | fcntl.LOCK_NB)
        store, main = records(home, receiver, name), gr.records(solo_home, receiver)
        gr.state(root, 'preparing', receiver=receiver, cue=name, datasets=list(datasets))
        planned = {d: gr.cells_of(d) for d in datasets}
        with (base.BASE/'.controlled-pilot.lock').open('a+') as gpu:  # a shared lock on NFS needs a readable file
            gr.state(root, 'waiting_for_gpu_lock', receiver=receiver, cue=name)
            fcntl.flock(gpu, fcntl.LOCK_SH)
            gr.state(root, 'loading_model', receiver=receiver, cue=name)
            models, seconds = gr.load(planned[datasets[0]][0], [receiver])
            try:
                done = {}
                for d in datasets:
                    cfg, cells = planned[d]
                    chosen = None if only is None else [gr.ITEM_ID[d] % n for n in only]
                    done[d] = work(store, main, models, cfg, d, cells, receiver, name, chosen, seconds, tasks)
                whole = only is None and set(tasks) == set(TASKS)
                failed = any(v['failures'] for v in done.values())
                gr.state(root, ('completed_with_failures' if failed else 'completed') if whole else 'part_done',
                         receiver=receiver, cue=name, done=done, only=only, tasks=list(tasks))
            except BaseException as error:
                gr.state(root, 'failed', receiver=receiver, cue=name, error=repr(error),
                         detail=traceback.format_exc())
                raise
            finally:
                for m in models.values():
                    m.close()


def check(name='user', datasets=(AIME, MMLU)):
    """No model: what the run will ask, per dataset and receiver."""
    p, fingerprint = plan(name)
    out = dict(cue=name, fingerprint=fingerprint, wording=p['wording'], wording_digest=p['wording_digest'])
    for d in datasets:
        _, cells = gr.cells_of(d)
        reqs = [r for _, found in gr.by_item(cells).values() for r in found]
        out[d] = dict(items=len({c['item']['id'] for c in cells}), unique_prefixes=len(reqs),
                      by_receiver=Counter(r['key'][0] for r in reqs),
                      received=Counter(r['key'][0] + ' ' + r['seam'] for r in reqs))
    print(json.dumps(out, ensure_ascii=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['check', 'run'])
    parser.add_argument('receiver', nargs='?', choices=study.MODEL_KEYS)
    parser.add_argument('--cue', choices=sorted(CUES), default='user')
    parser.add_argument('--datasets', nargs='+', choices=[AIME, MMLU], default=[AIME, MMLU])
    parser.add_argument('--items', nargs='+', type=int, default=None, help='only these item numbers of each dataset')
    parser.add_argument('--store', default=None, help='folder of the reviewed records, under review-1213/')
    parser.add_argument('--alone', default=gr.STORE.name, help="folder of gate_run.py's records, for the solo run")
    parser.add_argument('--tasks', nargs='+', choices=TASKS, default=list(TASKS))
    args = parser.parse_args()
    if args.action == 'check':
        check(args.cue, args.datasets)
    else:
        require(args.receiver is not None, 'name the receiver model')
        run(args.receiver, args.cue, tuple(args.datasets), args.items,
            HERE/args.store if args.store else None, HERE/args.alone, tuple(args.tasks))
