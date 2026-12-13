"""Judge, then solve, with everything the receiver writes generated in this run (12/13 evening).

gate_probe.py measured the judgement and took what follows it from saved runs: KEEP from the saved plain
continuation, DISCARD from the saved run of the receiver alone. Here nothing the receiver writes comes from
an earlier run. For one receiver model, item by item:

  alone      the receiver solves the item from the problem statement: thinking on, budget 'full', seed 17.
             One request per item.
  probe      the four judgement probes of gate_probe.py on every unique received prefix, one forward pass
             each, nothing sampled.
  continued  the receiver continues every unique received prefix in the same open thinking, with no review
             text: thinking on, budget 'full', seed 17. See "The seam" below.

A cell then gets `continued` when the rule says KEEP and `alone` when it says DISCARD. Both are generated
for every prefix, so the plain continuation and the receiver alone are measured in the same run as the
rule, and another probe or threshold can be read from the same records (gate_report.py). RULE is fixed
before the run: `think_path` at threshold 0, the reply the receiver finds more likely.

Still taken from earlier runs, as in every run since fixed_receiver_on: the provider's reasoning, where it
is cut, and the provider's time up to the cut. AIME uses the 정답 노출 전 prefixes (review_screened.py),
MMLU-Pro the original cuts of all 70 items. No saved receiver output is read here.

The seam. The pinned prompt puts a line break after the received reasoning: "<think>\n" + reasoning + "\n".
In Qwen3's format a finished reasoning is followed by "\n</think>", so after a reasoning that is cut in the
middle of a sentence the line break puts the receiver where a closing tag usually comes. In the saved
MMLU-Pro rows of fixed_receiver_on the receiver then wrote no reasoning at all on 267 of the 515 handoffs
with a cut reasoning (and was right on 157 of them, against 191 of the 248 where it went on); seam_test.py
repeated it with the same seed: with the line break 7 generated tokens, without it 100 to 2,000. So here
(GENERATION 2) a reasoning that is cut partway is continued `direct`ly at the cut, with nothing added; a
whole reasoning (the provider closed its thinking there) keeps the `newline` of the pinned prompt, which is
where its own line break was. The saved rows of fixed_receiver_on are the old seam on the same prefixes.

One process serves one receiver model on its own GPU, so the two receivers can run side by side. Each holds
the GPU lock in shared mode (every other job takes it exclusively, and waits) and its own worker lock.

Records. `alone` and `continued` do not depend on any probe; their store is bound to GENERATION, which
names the request and the pinned files it is built with. A probe record carries the digest of its own
wording in its key, so a probe that is added or reworded later gets new records and leaves the others as
they are. Every record names the gate_run.py that wrote it (`written_by`).

    python -u review-1213/gate_run.py check
    python -u review-1213/gate_run.py run qwen3_8b [--datasets aime2025 mmlupro] [--items 8 10] [--store run]
                                                   [--tasks alone probe continued]
"""
import argparse
import fcntl
import json
import os
import sys
import time
import traceback
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import gate_branch as gb
import gate_probe as gp

cal, rc, rs, base, study, ctl = gp.cal, gp.rc, gp.rs, gp.base, gp.study, gp.ctl
require, other = gp.require, gp.other
AIME, MMLU = gp.AIME, gp.MMLU
STORE = HERE/'run'
PROBES = ('think_path', 'judge_path', 'judge_path_neutral', 'judge_keep')
RULE = dict(probe='think_path', threshold=0.0)
ITEM_ID = {AIME: 'aime2025/test/%d', MMLU: 'mmlupro/validation/%d'}
TASKS = ('alone', 'probe', 'continued')
PINNED = ('study.py', 'review-1209/calibrate_review.py', 'review-1209/review_continue.py',
          'review-1209/review_screened.py', 'review-1213/gate_branch.py')
GENERATION = 2  # raise it when `generate` or the choice of prefixes changes what a record means
SEAMS = ('newline', 'direct')


def probe_digest(name):
    """The wording and the reply forms of one probe."""
    return study.digest(json.loads(json.dumps({k: gp.PROBES[name].get(k) for k in
                                               ('cue', 'shown', 'ask', 'positive', 'negative')})))


def plan():
    """(plan, fingerprint of the generated records, fingerprint of the probe records)."""
    pinned = {n: study.sha(HERE.parent/n) for n in PINNED}
    generation = dict(
        version=GENERATION, design='the receiver alone, and the plain continuation of every received prefix',
        receiver="thinking on, budget 'full' (what is left of the context), seed 17, sampling of fixed_receiver_on",
        prefixes={AIME: '정답 노출 전 (review_screened.py)', MMLU: 'original cuts of fixed_receiver_on, all items'},
        requests='one per item for the receiver alone; one continuation per unique (receiver, prefix)',
        seam='a reasoning cut partway is continued directly at the cut; a whole reasoning keeps the line break of '
             'the pinned prompt', files=pinned)
    probe = dict(kind='next-token probe of gate_probe.py; the wording is part of each record key', files=pinned)
    p = json.loads(json.dumps(dict(generation=generation, probe=probe, rule=RULE,
                                   probes={n: probe_digest(n) for n in PROBES})))
    return p, study.digest(p['generation']), study.digest(p['probe'])


class Records:
    """The records of one receiver: generated requests and probes, each bound to its own fingerprint."""

    def __init__(self, root, generation, probe):
        self.root = root
        self.files = dict(alone=study.Files(root, generation), continued=study.Files(root, generation),
                          probe=study.Files(root, probe))
        self.written_by = study.sha(Path(__file__).resolve())

    def read(self, role, key):
        return self.files[role].read(role, key)

    def save(self, role, key, data):
        return self.files[role].save(role, key, dict(data, written_by=self.written_by))


def mmlu_cells(data, cfg, original):
    """Every MMLU-Pro cut that the provider runs saved, with the checks of fixed_receiver_on; no receiver row is read."""
    saved = study.Study(base.HERE, base.ARCHIVE, data, cfg, original, (), {})
    index = rc.original_index(saved, rc.FIXED)
    cells = []
    for item in data[MMLU]:
        for provider, method, level in rc.cohort(item):
            point, full_cost, source_ref, stop = rc.saved_point(saved, item, provider, method, level, index)
            cells.append(dict(item=item, provider=provider, method=method, level=level, point=point,
                              full_cost=full_cost, source_ref=source_ref, stop=stop,
                              action='keep' if point.get('text') else 'no_delivery'))
    return cells


def cells_of(dataset):
    """(configs, cells) of one dataset."""
    if dataset == AIME:
        _, cfg, _, _, _, cells = rs.prepare()
        return cfg, cells
    require(dataset == MMLU, 'unknown dataset')
    data, cfg, _, original = base.setup()
    return cfg, mmlu_cells(data, cfg, original)


def load(configs, keys):
    """rc.load_models for the named models only: same backend, environment check and warm-up."""
    cfg = configs[study.DATA[0]]
    models, seconds = {}, {}
    try:
        for m in keys:
            started = time.perf_counter()
            mdl = study.create_backend('transformers', study.MODELS[m], cfg['devices'][m], cfg['dtype'])
            seconds[m] = time.perf_counter() - started
            models[m] = mdl
            reference = study.read_json(base.ARCHIVE/study.DATA[0]/'environment'/(m+'.json'))
            require(all(mdl.metadata.get(k) == reference[k] for k in
                        ('repo', 'revision', 'model', 'dtype', 'device', 'torch', 'transformers', 'gpu')),
                    'environment differs from the original models')
            warm = study.make_prompt(mdl.tokenizer, mdl.spec, 'Return <answer>A</answer>.', False)
            mdl.generate(warm, cfg['answer_tokens'], 0, cfg['sampling'], answer_domain={'kind': 'choice', 'labels': ['A']})
        return models, seconds
    except BaseException:
        for mdl in models.values():
            mdl.close()
        raise


def whole(cell):
    """True when the cell hands over the provider's whole reasoning: the provider closed its thinking there."""
    return bool(cell['action'] == 'keep' and cell['stop'] == 'natural'
                and (cell['method'] == 'online' or int(cell['level']) == 100))


def seam_of(req, cells):
    """'newline' for a whole reasoning, 'direct' for one that is cut partway; the cells that share it have to agree."""
    same = [c for c in cells if other(c['provider']) == req['key'][0] and cal.prefix_of(c) == req['text']]
    kinds = {whole(c) for c in same}
    require(len(kinds) == 1, 'one prefix is a whole reasoning in one cell and a cut one in another')
    return 'newline' if kinds.pop() else 'direct'


def solve_at(model, item, cfg, prefix, planned):
    """study.solve with `planned` as the request of this prefix; the pinned prompt is put back afterwards."""
    pinned = ctl.think_prompt
    ctl.think_prompt = lambda tokenizer, spec, question, pre='': (
        planned if pre == prefix else pinned(tokenizer, spec, question, pre))
    try:
        return study.solve(model, item, cfg, 'full', prefix)
    finally:
        ctl.think_prompt = pinned


def generate(models, cfg, item, receiver, prefix, ref=None, seam='newline'):
    """One receiver request with thinking on; `prefix` stands in the open thinking, '' is the receiver alone.

    `seam` is what follows the prefix: the line break of the pinned prompt, or nothing ('direct'). `ref` is the
    earlier 정답 노출 전 request of a cut cell: apart from the seam the new request has to be that request.
    """
    require(seam in SEAMS and (bool(prefix) or seam == 'newline'), 'unknown seam')
    model = models[receiver]
    where = rc.residency(models)
    pinned = ctl.think_prompt(model.tokenizer, model.spec, study.question_prompt(item, 3), prefix)
    require(pinned.count('<think>\n') == 1 and pinned.endswith('<think>\n' + (prefix + '\n' if prefix else '')),
            'the pinned prompt is not the question with the prefix in the open thinking')
    planned = pinned[:-1] if seam == 'direct' else pinned
    res = solve_at(model, item, cfg[item['dataset']], prefix, planned) if seam == 'direct' else \
        study.solve(model, item, cfg[item['dataset']], 'full', prefix)
    row = dict(dataset=item['dataset'], item=item['id'], receiver=receiver, seed=17, budget='full', gold=item['answer'],
               seam=seam if prefix else None,
               status=res['status'], seconds=res['seconds'], flags=res.get('flags'),
               observations=res.get('observations'), residency=where, models_in_process=sorted(models))
    if not res['stages']:  # no room is left after the prefix for more reasoning and the answer
        return dict(row, sent=False, cause=res.get('cause'), predicted=None, correct=False, input_tokens=0,
                    output_tokens=0, trace_tokens=0, termination='not_sent', room=None, text='', speed=[],
                    prompt_sha=None, sampling=None)
    require(len(res['stages']) == 1, 'thinking and answer are one request in the pinned solver')
    st = res['stages'][0]
    require(st['prompt'] == planned and st['model'] == receiver
            and planned.endswith('<think>\n' + prefix + ('\n' if prefix and seam == 'newline' else '')),
            'receiver request is not the question with the prefix in the open thinking')
    require(st['seed'] == study.case_seed(17, item['id'], model.spec.key),
            'receiver seed is not the seed of the reported runs')
    if ref is not None:
        require(pinned == ref['prompt'] and st['seed'] == ref['seed'] and st['sampling'] == ref['sampling']
                and receiver == ref['model'], 'request differs from the earlier 정답 노출 전 request')
    tr = res.get('additional_trace') or {}
    inp, out = rc.stage_counts(res['stages'])
    return dict(row, sent=True, cause=None, predicted=res['evaluation'].get('answer'),
                correct=bool(res['status'] == 'completed' and res['evaluation'].get('correct')),
                input_tokens=inp, output_tokens=out, trace_tokens=len(tr.get('ids') or []),
                termination=tr.get('termination'), room=tr.get('effective_budget'), text=tr.get('text') or '',
                speed=rc.generation_metrics(res['stages']), prompt_sha=rs.sha_text(planned), sampling=st['sampling'])


def keys_of(dataset, item_id, receiver, prefix_sha=None):
    """The store keys of one item (alone) or one received prefix (probes, continued)."""
    if prefix_sha is None:
        return dict(alone=('alone', dataset, item_id, receiver, 17))
    made = {p: ('probe', p, probe_digest(p), dataset, item_id, receiver, prefix_sha) for p in PROBES}
    made['continued'] = ('continued', dataset, item_id, receiver, prefix_sha, 17)
    return made


def state(root, label, **fields):
    study.atomic_json(root/'status.json', dict(state=label, pid=os.getpid(), at=study.now(), **fields))


def by_item(cells, receiver=None):
    """item id -> (item, its unique received prefixes), in cell order; `receiver` keeps one receiver's prefixes.

    The prefixes are collected item by item: two items may hand over the same short text.
    """
    grouped = {}
    for c in cells:
        grouped.setdefault(c['item']['id'], []).append(c)
    return {i: (cs[0]['item'], [dict(r, seam=seam_of(r, cs)) for r in gb.requests(cs)
                                if receiver is None or r['key'][0] == receiver])
            for i, cs in grouped.items()}


MAX_FAILURES_IN_A_ROW = 5


def work(store, models, cfg, dataset, cells, receiver, only=None, load_seconds=None, tasks=TASKS):
    """What this receiver writes for one dataset, item by item; a saved record is not generated again.

    A request that fails one of its checks is not saved; it is listed in the status and the run goes on, so
    that one item cannot cost an unattended night. Several failures in a row stop the run.
    """
    require(bool(tasks) and all(t in TASKS for t in tasks), 'unknown task')
    items = by_item(cells, receiver)
    require(only is None or all(i in items for i in only), 'unknown item')
    chosen = [i for i in items if only is None or i in only]
    made, failures, row_of_failures = Counter(), [], [0]

    def attempt(role, key, build, item_id, task):
        """Generate and save one record unless it is saved already."""
        if store.read(role, key) is not None:
            return
        state(store.root, 'running', receiver=receiver, dataset=dataset, item=item_id, task=task,
              items_done=chosen.index(item_id), items=len(chosen), generated=dict(made), failures=failures,
              load_seconds=load_seconds, only=only)
        try:
            store.save(role, key, build())
        except Exception as error:  # a failed check or a failed request; nothing is saved for it
            failures.append(dict(item=item_id, task=task, error=repr(error)[:300]))
            row_of_failures[0] += 1
            require(row_of_failures[0] < MAX_FAILURES_IN_A_ROW, 'several requests failed in a row: ' + repr(error)[:300])
            return
        row_of_failures[0] = 0
        made[role] += 1

    for item_id in chosen:
        item, reqs = items[item_id]
        if 'alone' in tasks:
            attempt('alone', keys_of(dataset, item_id, receiver)['alone'],
                    lambda: generate(models, cfg, item, receiver, ''), item_id, 'alone')
        for req in reqs:
            cell, sha = req['cell'], req['key'][1]
            keys = keys_of(dataset, item_id, receiver, sha)
            where = '+'.join(req['cells'])
            for probe in PROBES if 'probe' in tasks else ():
                attempt('probe', keys[probe], lambda: dict(gp.ask(models, cfg, req, probe), dataset=dataset),
                        item_id, 'probe ' + probe + ' ' + where)
            if 'continued' in tasks:
                attempt('continued', keys['continued'], lambda: dict(
                    generate(models, cfg, item, receiver, req['text'],
                             cell['screened_ref'] if cell['action'] == 'cut' else None, req['seam']),
                    provider=cell['provider'], prefix_sha=sha, prefix_tokens=req['prefix_tokens'], cells=req['cells'],
                    screening=cell['action'], prefix_tail=req['text'][-300:]), item_id, 'continued ' + where)
    return dict(items=len(chosen), requests=sum(len(items[i][1]) for i in chosen), generated=dict(made),
                failures=failures)


def records(home, receiver):
    """The records of one receiver under the plan as it is now; the folder keeps the plan it was started with."""
    p, generation, probe = plan()
    manifest = home/'protocol.json'
    if manifest.exists():
        kept = study.read_json(manifest)
        require(kept['generation'] == generation and kept['probe'] == probe,
                'the generation or the probe reading of this folder changed; use a new folder')
    else:
        study.atomic_json(manifest, dict(plan=p, generation=generation, probe=probe))
    return Records(home/receiver, generation, probe)


def run(receiver, datasets=(AIME, MMLU), only=None, folder=None, tasks=TASKS):
    require(receiver in study.MODEL_KEYS and bool(datasets) and all(d in (AIME, MMLU) for d in datasets),
            'unknown receiver or dataset')
    home = folder or STORE
    root = home/receiver
    root.mkdir(parents=True, exist_ok=True)
    with (root/'worker.lock').open('a') as single:
        fcntl.flock(single, fcntl.LOCK_EX | fcntl.LOCK_NB)
        store = records(home, receiver)
        state(root, 'preparing', receiver=receiver, datasets=list(datasets))
        planned = {d: cells_of(d) for d in datasets}
        with (base.BASE/'.controlled-pilot.lock').open('a+') as gpu:  # a shared lock on NFS needs a readable file
            state(root, 'waiting_for_gpu_lock', receiver=receiver)
            fcntl.flock(gpu, fcntl.LOCK_SH)
            state(root, 'loading_model', receiver=receiver)
            models, seconds = load(planned[datasets[0]][0], [receiver])
            try:
                done = {}
                for d in datasets:
                    cfg, cells = planned[d]
                    chosen = None if only is None else [ITEM_ID[d] % n for n in only]
                    done[d] = work(store, models, cfg, d, cells, receiver, chosen, seconds, tasks)
                whole = only is None and set(tasks) == set(TASKS)
                failed = any(v['failures'] for v in done.values())
                state(root, ('completed_with_failures' if failed else 'completed') if whole else 'part_done',
                      receiver=receiver, done=done, only=only, tasks=list(tasks))
            except BaseException as error:
                state(root, 'failed', receiver=receiver, error=repr(error), detail=traceback.format_exc())
                raise
            finally:
                for m in models.values():
                    m.close()


def check(datasets=(AIME, MMLU)):
    """No model: what the run will ask, per dataset and receiver."""
    out = dict(generation=plan()[1], probe=plan()[2], rule=RULE, probes=list(PROBES))
    for d in datasets:
        _, cells = cells_of(d)
        reqs = [r for _, found in by_item(cells).values() for r in found]
        out[d] = dict(cells=len(cells), items=len({c['item']['id'] for c in cells}),
                      actions=Counter(c['action'] for c in cells), unique_prefixes=len(reqs),
                      by_receiver=Counter(r['key'][0] for r in reqs),
                      seams=Counter(r['key'][0] + ' ' + r['seam'] for r in reqs))
    print(json.dumps(out, ensure_ascii=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['check', 'run'])
    parser.add_argument('receiver', nargs='?', choices=study.MODEL_KEYS)
    parser.add_argument('--datasets', nargs='+', choices=[AIME, MMLU], default=[AIME, MMLU])
    parser.add_argument('--items', nargs='+', type=int, default=None, help='only these item numbers of each dataset')
    parser.add_argument('--store', default=STORE.name, help='folder of the records, under review-1213/')
    parser.add_argument('--tasks', nargs='+', choices=TASKS, default=list(TASKS))
    args = parser.parse_args()
    if args.action == 'check':
        check(args.datasets)
    else:
        require(args.receiver is not None, 'name the receiver model')
        run(args.receiver, tuple(args.datasets), args.items, HERE/args.store, tuple(args.tasks))
