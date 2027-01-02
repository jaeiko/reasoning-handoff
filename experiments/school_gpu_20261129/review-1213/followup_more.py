"""More questions for followup_run.py, after its own queue (12/27; the user allowed about two weeks of GPU time).

MMLU-Pro is where the ten-step handoff looked best, with 70 questions, too few to tell a difference of a few
answers from chance. So 230 new questions of its test split are added (`mmlupro`: the 70 were its validation
split; same preparation, handoff.data.prepare, seed 17), and the other 127 readable questions of GPQA-Diamond
(`gpqa`). AIME is not extended: there the ten-step handoff was below the 8B alone at every step.

Every request is made by followup_run.work with the settings of that dataset (MMLU-Pro online caps 256/512/1024).
The stages are ordered by what they answer, so the queue can be stopped after any of them: the ten-step handoff
with all its controls first, then the review of ordinary cuts, then the judge. Records live in their own folder.

    HF_HUB_OFFLINE=0 python -u review-1213/followup_more.py prepare
    python -u review-1213/followup_more.py run qwen3_4b [--count 1 --store x]
"""
import argparse
import fcntl
import json
import time
import traceback
from pathlib import Path

import followup_run as fr

HERE = Path(__file__).resolve().parent
sr, gr, study, base, require, other = fr.sr, fr.gr, fr.study, fr.base, fr.require, fr.other
MMLU, GPQA = fr.MMLU, fr.GPQA
STORE = HERE/'followup-more-1227'
FILES = {MMLU: HERE/'gpqa-1227'/'mmlupro-more.jsonl', GPQA: HERE/'gpqa-1227'/'gpqa-more.jsonl'}
COUNTS = {MMLU: 230, GPQA: 127}
CAPS = {MMLU: study.CAPS[MMLU], GPQA: fr.CAPS}
# `self` needs no run of the other model, so it comes before `steps`: a model that is ahead works instead of waiting.
STEPS, CUTS, JUDGE = ('alone', 'direct', 'provider', 'self', 'steps'), ('reviewed', 'immediate'), ('judge',)
STAGES = tuple((d, tasks) for tasks in (STEPS, CUTS, JUDGE) for d in (MMLU, GPQA))
VERSION = 1


def usable(items, seen):
    """The items whose option labels the pinned code can read and whose question is not one of `seen`."""
    out = []
    for item in items:
        try:
            study.answer_domain(item)
        except ValueError:
            continue
        if item['question'] not in seen:
            out.append(item)
            seen = seen | {item['question']}
    return out


def write(path, items):
    require(not path.exists(), 'prepared already: ' + path.name)
    path.write_text(''.join(json.dumps(i, ensure_ascii=False) + '\n' for i in items), encoding='utf-8')
    print(path.name, len(items), study.sha(path), flush=True)


def prepare():
    from handoff.data import prepare as original
    data, _ = fr.setup()
    raw = FILES[MMLU].with_name('mmlupro-test-300.jsonl')
    if not raw.exists():
        original(MMLU, raw, 300, 17, 'evaluation')
    fresh = usable(study.load_items(raw), {i['question'] for i in data[MMLU]})
    require(len(fresh) >= COUNTS[MMLU], 'too few new MMLU-Pro questions')
    write(FILES[MMLU], fresh[:COUNTS[MMLU]])
    everything = fr.items_of(fr.ITEMS.with_name('gpqa_diamond.csv'))
    require(everything[:fr.COUNT] == data[GPQA], 'the first GPQA questions are not those of followup_run.py')
    write(FILES[GPQA], everything[fr.COUNT:])


def records(home, model):
    p = json.loads(json.dumps(dict(version=VERSION, followup=fr.plan()[1], caps=CAPS,
                                   questions={d: study.sha(f) for d, f in FILES.items()})))
    fingerprint, manifest = study.digest(p), home/'protocol.json'
    if manifest.exists():
        require(study.read_json(manifest)['fingerprint'] == fingerprint, 'the plan of this folder changed')
    else:
        home.mkdir(parents=True, exist_ok=True)
        study.atomic_json(manifest, dict(plan=p, fingerprint=fingerprint))
    return fr.Records(home/model, fingerprint)


def stages(store, others, models, cfg, data, model, seconds=None, count=None):
    """Every stage in order; a task that needs the other model's runs waits for its marker."""
    done = {}
    for dataset, tasks in STAGES:
        items = data[dataset][:count]
        ids = [i['id'] for i in items]
        fr.CAPS = CAPS[dataset]  # followup_run.cuts reads the online caps from there
        for task in tasks:
            while task in fr.NEEDS and not fr.ready(others.root, dataset, fr.NEEDS[task], ids):
                gr.state(store.root, 'waiting_for_other_model', model=model, dataset=dataset, task=task,
                         needs=fr.NEEDS[task], done=done)
                time.sleep(fr.WAIT_SECONDS)
            name = dataset + ' ' + task
            done[name] = fr.work(store, others, models, cfg, items, model, task, seconds)
            study.atomic_json(fr.marker(store.root, dataset, task), dict(items=ids, at=study.now(), done=done[name]))
    return done


def run(model, count=None, home=STORE):
    require(model in study.MODEL_KEYS, 'unknown model')
    root = home/model
    root.mkdir(parents=True, exist_ok=True)
    with (root/'worker.lock').open('a') as single:
        fcntl.flock(single, fcntl.LOCK_EX | fcntl.LOCK_NB)
        store, others = records(home, model), records(home, other(model))
        _, cfg = fr.setup()
        data = {d: study.load_items(f) for d, f in FILES.items()}
        require({d: len(i) for d, i in data.items()} == COUNTS, 'the questions changed')
        with (base.BASE/'.controlled-pilot.lock').open('a+') as gpu:
            gr.state(root, 'waiting_for_gpu_lock', model=model)
            fcntl.flock(gpu, fcntl.LOCK_SH)
            gr.state(root, 'loading_model', model=model)
            models, seconds = gr.load(cfg, [model])
            try:
                done = stages(store, others, models, cfg, data, model, seconds, count)
                failed = any(v['failures'] for v in done.values())
                gr.state(root, 'completed_with_failures' if failed else 'completed', model=model, done=done)
            except BaseException as error:
                gr.state(root, 'failed', model=model, error=repr(error), detail=traceback.format_exc())
                raise
            finally:
                for m in models.values():
                    m.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['prepare', 'run'])
    parser.add_argument('model', nargs='?')
    parser.add_argument('--count', type=int, default=None, help='only the first items of each dataset')
    parser.add_argument('--store', default=STORE.name)
    args = parser.parse_args()
    prepare() if args.action == 'prepare' else run(args.model, args.count, HERE/args.store)
