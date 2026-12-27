"""The missing control and a third dataset, under the conditions of the runs since 12/13 (12/27).

Two things the user asked for on 12/27. Requests, seed (17), sampling, budgets, cues, answer instruction and
scoring are those of steps_run.py, careful_run.py and gate_run.py, whose functions make every request here;
those files and their records are only read.

1. The control that was missing. Every ten-step handoff went to the other model, so a difference to a model
   alone could come from the other model or from being stopped at a step and started again. `self` gives a
   model its OWN ten-step reasoning up to step n, with the same text and the same cue that the other model
   got (4B->4B beside 4B->8B, 8B->8B beside 8B->4B): only the receiver differs. AIME 2025 and MMLU-Pro read
   the provider runs saved in steps-v6; AIME drops the steps that hold the official answer, as there.

2. GPQA-Diamond (`gpqa`), 70 of the 198 questions, as many as MMLU-Pro. It is multiple choice and follows the
   MMLU-Pro rules: every cut is handed over and answer exposure is recorded as a flag, not removed.

   alone      the model from the problem statement, thinking on, budget 'full', every token timed. It is the solo
              control and the reasoning that is cut: the first 1024/2048/4096 tokens (online) and the last
              sentence end within 25/50/75% and all of it (offline, natural end only).
   direct     the model alone, answering at once after the stop instruction, thinking closed.
   provider   the ten-step run of steps_run.py (version 6, StepForcer).
   steps      the other model's step n: `reviewed` (goes on after the cue) and `immediate` (stop instruction).
   self       the model's own step n, both arms.
   reviewed   every unique cut of the other model, then the cue of careful_run.py, thinking on.
   immediate  the same cuts, stop instruction, thinking closed.
   judge      the four probes of gate_probe.py on every cut, and the plain continuation of gate_run.py. The
              rule is the one fixed there: KEEP -> plain continuation, DISCARD -> the model alone.

Two choices are new, because GPQA has no earlier run. The online caps are 1024/2048/4096: MMLU-Pro's caps are
about 1/6, 1/3 and 2/3 of the solo length, and GPQA solo runs were expected to be about four times as long.
An online cut is read from the solo run, not generated again: the online request of study.py has the same
prompt, seed and sampling, so its tokens are the first tokens of the solo run. `verify` generates the online
request itself on named items and compares the tokens.

Questions. The public file of OpenAI's simple-evals, its option order (random.Random(0) over the rows), then
random.Random(17) shuffles the 197 questions that the pinned code can read (see UNREADABLE) and the first 70 are
taken (as handoff.data.prepare does), before any model saw one. GPQA asks not to post its questions in plain text: the item file stays on the server.

    python -u review-1213/followup_run.py prepare gpqa_diamond.csv
    python -u review-1213/followup_run.py check
    python -u review-1213/followup_run.py run qwen3_4b control            # self on AIME 2025 and MMLU-Pro
    python -u review-1213/followup_run.py run qwen3_4b gpqa [--tasks alone direct ...] [--count 1] [--store x]
    python -u review-1213/followup_run.py verify qwen3_4b --count 1 [--store x]
"""
import argparse
import csv
import fcntl
import hashlib
import json
import random
import sys
import time
import traceback
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import steps_run as sr

cr, gr = sr.cr, sr.gr
gp, rs, base, study, ctl = gr.gp, gr.rs, gr.base, gr.study, gr.ctl
require, other = gr.require, gr.other
AIME, MMLU, GPQA = gr.AIME, gr.MMLU, 'gpqa'
STORE = HERE/'followup-1227'
ITEMS = HERE/'gpqa-1227'/'gpqa.jsonl'
CSV_MD5 = '6a723db56f8c474964f105e77b6f18b1'  # Content-MD5 of the public file on 12/27
COUNT, SEED = 70, 17
UNREADABLE = (25,)  # its text has a line '(B) ...' of its own, so the pinned code cannot tell the option labels apart
CAPS = (1024, 2048, 4096)
CUE = 'user'
TASKS = ('alone', 'direct', 'provider', 'self', 'steps', 'reviewed', 'immediate', 'judge')
NEEDS = {'steps': 'provider', 'reviewed': 'alone', 'immediate': 'alone', 'judge': 'alone'}  # of the other model
PINNED = cr.PINNED + ('boundaries.py', 'measurement/exposure.py', 'measurement/cuts.py',
                      'review-1213/careful_run.py', 'review-1213/steps_run.py')
VERSION = 1  # raise it when a request or a cut changes what a record means
WAIT_SECONDS = 60


def items_of(path):
    """The questions as items (all 198 but UNREADABLE), in the option order of simple-evals, then the fixed random order of ours."""
    rows, order, out = list(csv.DictReader(Path(path).open(encoding='utf-8', newline=''))), random.Random(0), []
    for i, row in enumerate(rows):
        options = [row[k].strip() for k in ('Correct Answer', 'Incorrect Answer 1', 'Incorrect Answer 2',
                                            'Incorrect Answer 3')]
        permutation = order.sample(range(4), 4)
        question = row['Question'].strip() + '\n' + '\n'.join(
            f'({"ABCD"[k]}) {options[p]}' for k, p in enumerate(permutation))
        item = dict(id=f'gpqa/diamond/{i}', dataset=GPQA, question=question, answer='ABCD'[permutation.index(0)],
                    kind='choice', category=row.get('High-level domain'))
        if i in UNREADABLE:
            continue
        require(study.answer_domain(item)['labels'] == list('ABCD'), 'options cannot be read: ' + item['id'])
        study.question_prompt(item, 3)
        out.append(item)
    random.Random(SEED).shuffle(out)
    return out


def prepare(path):
    require(hashlib.md5(Path(path).read_bytes()).hexdigest() == CSV_MD5, 'not the GPQA-Diamond file of simple-evals')
    items = items_of(path)
    require(len({i['id'] for i in items}) == len(items) == 198 - len(UNREADABLE), 'GPQA-Diamond has 198 questions')
    require(not ITEMS.exists(), 'the questions are prepared already')
    ITEMS.parent.mkdir(parents=True, exist_ok=True)
    ITEMS.write_text(''.join(json.dumps(i, ensure_ascii=False) + '\n' for i in items[:COUNT]), encoding='utf-8')
    print(dict(count=COUNT, of=len(items), domains=Counter(i['category'] for i in items[:COUNT]),
               answers=Counter(i['answer'] for i in items[:COUNT]), sha=study.sha(ITEMS)))


def plan():
    p = dict(version=VERSION, steps=sr.plan()[1], cue=CUE, cue_digest=cr.cue_digest(CUE), caps=CAPS,
             ratios=study.RATIOS, probes={n: gr.probe_digest(n) for n in gr.PROBES}, rule=gr.RULE,
             design=__doc__.split('Two choices are new')[0], questions=study.sha(ITEMS),
             files={n: study.sha(HERE.parent/n) for n in PINNED})
    p = json.loads(json.dumps(p))
    return p, study.digest(p)


class Records:
    def __init__(self, root, fingerprint):
        self.root = root
        self.files = study.Files(root, fingerprint)
        self.written_by = study.sha(Path(__file__).resolve())

    def read(self, role, key):
        return self.files.read(role, key)

    def save(self, role, key, data):
        return self.files.save(role, key, dict(data, written_by=self.written_by))


def records(home, model):
    p, fingerprint = plan()
    manifest = home/'protocol.json'
    if manifest.exists():
        require(study.read_json(manifest)['fingerprint'] == fingerprint,
                'the plan or the pinned files of this folder changed; use a new folder')
    else:
        home.mkdir(parents=True, exist_ok=True)
        study.atomic_json(manifest, dict(plan=p, fingerprint=fingerprint))
    return Records(home/model, fingerprint)


def key_of(role, item, model, *more):
    """alone, direct, provider: (role, dataset, item, model, 17); a received prefix adds its provider and hash."""
    return (role, item['dataset'], item['id'], model, *more, 17)


def scored(res):
    """The fields every record shares; a request without room is recorded as not sent."""
    row = dict(status=res['status'], seconds=res['seconds'], flags=res.get('flags'),
               observations=res.get('observations'), sent=bool(res['stages']))
    if not res['stages']:
        return dict(row, cause=res.get('cause'), predicted=None, correct=False, input_tokens=0, output_tokens=0)
    require(len(res['stages']) == 1, 'thinking and answer are one request in the pinned solver')
    inp, out = gr.rc.stage_counts(res['stages'])
    return dict(row, cause=None, predicted=res['evaluation'].get('answer'),
                correct=bool(res['status'] == 'completed' and res['evaluation'].get('correct')),
                input_tokens=inp, output_tokens=out, prompt_sha=rs.sha_text(res['stages'][0]['prompt']),
                speed=gr.rc.generation_metrics(res['stages']))


def alone(models, cfg, item, model):
    """The solo run, with the clock of every token: the control and the reasoning that is cut."""
    clock = sr.make_clock(models[model])
    res = study.solve(models[model], item, cfg[item['dataset']], 'full', '', clock=clock)
    row = dict(scored(res), dataset=item['dataset'], item=item['id'], model=model, seed=17, budget='full',
               gold=item['answer'])
    if not row['sent']:
        return dict(row, ids=[], token_us=[], natural_close=False, termination='not_sent', text='')
    st, tr = res['stages'][0], res.get('additional_trace') or {}
    ids, ticks = list(tr.get('ids') or []), list(clock.ticks_us)
    require(st['seed'] == study.case_seed(17, item['id'], model) and st['generation']['ids'][:len(ids)] == ids
            and len(ticks) == len(st['generation']['ids']) and ticks == sorted(ticks),
            'the solo run has not the seed of the runs, or its clock is not one tick per token')
    return dict(row, ids=ids, token_us=ticks, natural_close=bool(tr.get('natural_close')),
                termination=tr.get('termination'), text=tr.get('text') or '', sampling=st['sampling'])


def cuts(source, tokenizer):
    """The unique prefixes of one solo run: online caps, then offline ratios; equal prefixes are one request.

    `whole`: the provider closed its thinking there; only the plain continuation treats it differently.
    """
    ids, found = source['ids'], {}

    def add(name, n, text, whole):
        sha = rs.sha_text(text)
        p = found.setdefault(sha, dict(prefix_sha=sha, text=text, tokens=n, seconds=source['token_us'][n - 1] / 1e6,
                                       whole=whole, cells=[]))
        require(p['whole'] == whole, 'one prefix is a whole reasoning in one cell and a cut one in another')
        p['cells'].append(name)

    for cap in CAPS:
        try:
            cut = study.cut_trace(ids[:cap], tokenizer, 1.0, 'token')
        except study.NoUsablePrefixError:
            continue
        add(f'online:{cap}', cut['tokens'], cut['text'], source['natural_close'] and cut['tokens'] == len(ids))
    for pct in study.RATIOS if source['natural_close'] and source['text'].strip() else ():
        try:
            cut = study.cut_trace(ids, tokenizer, pct / 100, 'sentence_budget')
        except study.NoUsablePrefixError:
            continue
        add(f'offline:{pct}', cut['tokens'], cut['text'], cut['tokens'] == len(ids))
    return list(found.values())


def received(provider, point, source, item):
    """What a received prefix adds to a record."""
    audit = study.exposure_audit(point['text'], item['answer'], item['kind'])
    return dict(provider=provider, prefix_sha=point['prefix_sha'], prefix_tokens=point['tokens'],
                provider_seconds=point['seconds'], provider_record=source['record_digest'],
                prefix_tail=point['text'][-300:], cells=point.get('cells'), step=point.get('step'),
                gold_surface=audit['gold_surface_match'], gold_selection=audit['gold_selection_candidate'])


def reviewed(models, cfg, item, receiver, provider, point, source):
    """The provider's prefix, then the provider's cue, in the receiver's open thinking (steps_run, careful_run)."""
    cue = cr.CUES[CUE][provider]
    row = gr.generate(models, cfg, item, receiver, point['text'] + cue, None, 'direct')
    return dict(row, **received(provider, point, source, item), cue=CUE, cue_text=cue)


def immediate(models, cfg, item, receiver, provider, point, source):
    """The provider's prefix and the stop instruction in a closed thinking, budget 0 (the off_B arm)."""
    prefix = ctl.receiver_prefix({'kind': 'online', 'receiver_budget': 0, 'answer_transition': 'stop_instruction'},
                                 point['text'])
    res = study.solve(models[receiver], item, cfg[item['dataset']], 0, prefix)
    if res['stages']:
        prompt = res['stages'][0]['prompt']
        require('<think>\n' + prefix + '\n' in prompt and prompt.endswith('\n</think>\n\n'),
                'the immediate request did not keep the prefix in a closed thinking')
    return dict(scored(res), dataset=item['dataset'], item=item['id'], receiver=receiver, seed=17, budget=0,
                gold=item['answer'], **received(provider, point, source, item))


def direct(models, cfg, item, model):
    """The model alone, answering at once after the stop instruction (study.py's solo control of off_B)."""
    res = study.solve(models[model], item, cfg[item['dataset']], 0, ctl.STOP_INSTRUCTION)
    return dict(scored(res), dataset=item['dataset'], item=item['id'], model=model, seed=17, budget=0,
                gold=item['answer'])


def work(store, others, models, cfg, items, model, task, load_seconds=None, sources=None):
    """One task of one model, item by item; a saved record is not generated again. Failures as in gate_run.work.

    `sources` is the store that holds the model's own ten-step runs (the control reads those of steps-v6).
    """
    require(task in TASKS, 'unknown task')
    made, failures, in_a_row, skipped = Counter(), [], [0], Counter()
    tokenizer = models[model].tokenizer

    def attempt(role, key, build, item, where):
        if store.read(role, key) is not None:
            return
        gr.state(store.root, 'running', model=model, dataset=item['dataset'], task=task, item=item['id'], where=where,
                 items_done=items.index(item), items=len(items), generated=dict(made), failures=failures,
                 load_seconds=load_seconds)
        try:
            store.save(role, key, build())
        except Exception as error:  # nothing is saved for a failed request; the run goes on
            failures.append(dict(item=item['id'], role=role, where=where, error=repr(error)[:300]))
            in_a_row[0] += 1
            require(in_a_row[0] < gr.MAX_FAILURES_IN_A_ROW, 'several requests failed in a row: ' + repr(error)[:300])
            return
        in_a_row[0] = 0
        made[role] += 1

    for item in items:
        if task in ('alone', 'direct'):
            build = alone if task == 'alone' else direct
            attempt(task, key_of(task, item, model), lambda: build(models, cfg, item, model), item, task)
            continue
        if task == 'provider':
            attempt('provider', sr.provider_key(item['dataset'], item['id'], model),
                    lambda: sr.provider_run(models, cfg, item, model), item, task)
            continue
        provider = model if task == 'self' else other(model)
        if task in ('self', 'steps'):
            where_from = (sources or store) if task == 'self' else others
            source = where_from.read('provider', sr.provider_key(item['dataset'], item['id'], provider))
            points = sr.points(source, tokenizer, item) if source else []
        else:
            source = others.read('alone', key_of('alone', item, provider))
            points = cuts(source, tokenizer) if source else []
        if not source:
            skipped['no_source'] += 1
        for point in points:
            if point.get('action', 'keep') != 'keep':
                skipped[point['action']] += 1
                continue
            sha = point['prefix_sha']
            # steps and cuts are kept apart, and a step is part of its key, as in steps_run.py
            place = ('step', point['step']) if 'step' in point else ('cut',)
            where = f"{provider} " + (f"step {point['step']}" if 'step' in point else '+'.join(point['cells']))
            if task in ('self', 'steps', 'reviewed'):
                attempt('reviewed', key_of('reviewed', item, model, provider, *place, sha),
                        lambda: reviewed(models, cfg, item, model, provider, point, source), item, where)
            if task in ('self', 'steps', 'immediate'):
                attempt('immediate', key_of('immediate', item, model, provider, *place, sha),
                        lambda: immediate(models, cfg, item, model, provider, point, source), item, where)
            if task == 'judge':
                req = dict(key=(model, sha), cell=dict(item=item, provider=provider), text=point['text'],
                           prefix_tokens=point['tokens'], cells=point['cells'])
                for probe in gr.PROBES:
                    attempt('probe', key_of('probe', item, model, provider, probe, gr.probe_digest(probe), sha),
                            lambda: dict(gp.ask(models, cfg, req, probe), dataset=item['dataset']), item,
                            probe + ' ' + where)
                attempt('continued', key_of('continued', item, model, provider, sha), lambda: dict(
                    gr.generate(models, cfg, item, model, point['text'], None, 'newline' if point['whole'] else 'direct'),
                    **received(provider, point, source, item)), item, 'continued ' + where)
    return dict(items=len(items), generated=dict(made), skipped=dict(skipped), failures=failures)


def marker(root, part, task):
    return root/f'done-{part}-{task}.json'


def ready(root, part, task, ids):
    path = marker(root, part, task)
    return path.exists() and set(ids) <= set(study.read_json(path)['items'])


def setup():
    data, cfg, _, _ = base.setup()
    data[GPQA] = study.load_items(ITEMS)
    require(len(data[GPQA]) == COUNT, 'GPQA questions changed')
    cfg[GPQA] = dict(cfg[MMLU])  # the settings of the multiple-choice runs
    return data, cfg


def run(model, part, tasks=TASKS, count=None, home=STORE, verify=False):
    require(model in study.MODEL_KEYS and part in ('control', 'gpqa'), 'unknown model or part')
    root = home/model
    root.mkdir(parents=True, exist_ok=True)
    with (root/'worker.lock').open('a') as single:
        fcntl.flock(single, fcntl.LOCK_EX | fcntl.LOCK_NB)
        store, others = records(home, model), records(home, other(model))
        gr.state(root, 'preparing', model=model, part=part)
        data, cfg = setup()
        with (base.BASE/'.controlled-pilot.lock').open('a+') as gpu:  # a shared lock on NFS needs a readable file
            gr.state(root, 'waiting_for_gpu_lock', model=model, part=part)
            fcntl.flock(gpu, fcntl.LOCK_SH)
            gr.state(root, 'loading_model', model=model, part=part)
            models, seconds = gr.load(cfg, [model])
            done = {}
            try:
                if verify:
                    return check_online(store, models, cfg, data[GPQA][:count], model)
                jobs = [(d, 'self', data[d][:count]) for d in (MMLU, AIME)] if part == 'control' else \
                    [(GPQA, t, data[GPQA][:count]) for t in TASKS if t in tasks]
                sources = sr.records(sr.STORE, model) if part == 'control' else None
                for dataset, task, items in jobs:
                    ids = [i['id'] for i in items]
                    while part == 'gpqa' and task in NEEDS and not ready(others.root, part, NEEDS[task], ids):
                        gr.state(root, 'waiting_for_other_model', model=model, task=task, needs=NEEDS[task], done=done)
                        time.sleep(WAIT_SECONDS)
                    name = dataset + ' ' + task
                    done[name] = work(store, others, models, cfg, items, model, task, seconds, sources)
                    study.atomic_json(marker(root, part if part == 'gpqa' else part + '-' + dataset, task),
                                      dict(items=ids, at=study.now(), done=done[name]))
                failed = any(v['failures'] for v in done.values())
                gr.state(root, 'completed_with_failures' if failed else 'completed', model=model, part=part, done=done)
            except BaseException as error:
                gr.state(root, 'failed', model=model, part=part, done=done, error=repr(error),
                         detail=traceback.format_exc())
                raise
            finally:
                for m in models.values():
                    m.close()


def check_online(store, models, cfg, items, model):
    """The online request of study.py itself: its tokens have to be the first tokens of the saved solo run."""
    out = []
    for item in items:
        source = store.read('alone', key_of('alone', item, model))
        require(source is not None, 'run `alone` first')
        for cap in CAPS:
            t = ctl.thought(study.Request(), models[model], item, 17, cfg[GPQA], cap, '', 'donor_thought')
            out.append(dict(item=item['id'], cap=cap, tokens=len(t['ids']), same=t['ids'] == source['ids'][:cap]))
    study.atomic_json(store.root/'online-check.json', out)
    print(json.dumps(out), flush=True)
    require(all(r['same'] for r in out), 'an online request differs from the start of the solo run')


def check():
    """No model: the fingerprint and how many requests of the control the saved ten-step runs give."""
    data, _ = setup()
    out = dict(fingerprint=plan()[1], gpqa=len(data[GPQA]))
    for m in study.MODEL_KEYS:
        store = sr.records(sr.STORE, m)
        for d in (AIME, MMLU):
            rows = [store.read('provider', sr.provider_key(d, i['id'], m)) for i in data[d]]
            out[m + ' ' + d] = dict(provider_runs=sum(r is not None for r in rows),
                                    steps=sum(len(r['steps']) for r in rows if r))
    print(json.dumps(out, ensure_ascii=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['prepare', 'check', 'run', 'verify'])
    parser.add_argument('target', nargs='?', help='the csv file for prepare, else the model')
    parser.add_argument('part', nargs='?', choices=['control', 'gpqa'], default='gpqa')
    parser.add_argument('--tasks', nargs='+', choices=TASKS, default=list(TASKS))
    parser.add_argument('--count', type=int, default=None, help='only the first items of each dataset')
    parser.add_argument('--store', default=STORE.name, help='folder of the records, under review-1213/')
    args = parser.parse_args()
    if args.action == 'prepare':
        prepare(args.target)
    elif args.action == 'check':
        check()
    else:
        run(args.target, args.part, tuple(args.tasks), args.count, HERE/args.store, args.action == 'verify')
