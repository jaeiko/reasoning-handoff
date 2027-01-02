"""close_replay.py's rule for the records of followup_run.py and followup_more.py (1/2).

The same thing went wrong there: some receivers ended the message inside the open thinking, with the answer
written in it, so the pinned grammar never asked for the answer and the request counts as a quality failure.
The handoff and its control (the model that gets its own steps) have to be scored by one rule, so the rule of
close_replay.py is applied here unchanged: same prompt and seed, the receiver's own thinking up to its end of
the message, '</think>' forced as the first new token, only the answer sampled. Only the lookup of the source
run and of the received prefix differs, because these records also hold cuts of ordinary solo runs and plain
continuations (`continued`). Source records are only read; the new ones live in <folder>-close/. The rule-bound
score stays the reported one; the closed score and the plain count stand beside it.

    python -u review-1213/close_followup.py check followup-1227              # no model
    python -u review-1213/close_followup.py run followup-1227 qwen3_4b
    python -u review-1213/close_followup.py report followup-1227
"""
import argparse
import fcntl
import gzip
import json
import traceback
from collections import Counter, defaultdict
from pathlib import Path

import close_replay as cl
import followup_more as fm
import followup_run as fr

HERE = Path(__file__).resolve().parent
sr, gr, cr, study, ctl, rs, base, require = fr.sr, fr.gr, fr.cr, fr.study, fr.ctl, fr.rs, fr.base, fr.require
STORES = {fr.STORE.name: fr.records, fm.STORE.name: fm.records}
ROLES = ('reviewed', 'continued')  # the requests with the receiver's thinking on
VERSION = 1


def rows_of(store, role):
    """Every record of one role, read back through its checked store."""
    out = []
    for path in sorted((store.root/role).glob('*.json.gz')):
        with gzip.open(path, 'rt', encoding='utf8') as f:
            key = json.load(f)['key']
        out.append(store.read(role, tuple(key)))
    return out


def sources_of(name):
    """The runs whose reasoning was handed over, by record digest (the AIME and MMLU-Pro steps are in steps-v6)."""
    stores = [STORES[name](HERE/name, m) for m in study.MODEL_KEYS]
    if name == fr.STORE.name:
        stores += [sr.records(sr.STORE, m) for m in study.MODEL_KEYS]
    return {r['record_digest']: r for s in stores for role in ('provider', 'alone') for r in rows_of(s, role)}


def setup(name):
    data, cfg = fr.setup()
    if name == fm.STORE.name:
        data = {d: study.load_items(f) for d, f in fm.FILES.items()}
    return {i['id']: i for items in data.values() for i in items}, cfg


def prefix_of(rec, source, item, tokenizer, caps):
    """The text that was handed over, cut again from its source run and checked against the record."""
    require(source['record_digest'] == rec['provider_record'], 'not the source run of this record')
    if rec.get('step') is not None:
        points = [p for p in sr.points(source, tokenizer, item) if p['step'] == rec['step'] and p['action'] == 'keep']
    else:
        fr.CAPS = caps  # followup_run.cuts reads the online caps from there
        points = [p for p in fr.cuts(source, tokenizer) if p['prefix_sha'] == rec['prefix_sha']]
    require(len(points) == 1 and points[0]['prefix_sha'] == rec['prefix_sha'], 'the received prefix is not found again')
    return points[0]['text']


def rebuild(rec, source, item, tokenizer, spec, stops, caps):
    """The request of `rec` as it stood when the receiver ended the message; every part is checked against it."""
    lead = prefix_of(rec, source, item, tokenizer, caps) + (rec.get('cue_text') or '')
    require(rec.get('cue_text') in (None, cr.CUES[fr.CUE][rec['provider']]), 'another cue')
    seam = {'direct': '', 'newline': '\n'}[rec['seam']]
    pinned = ctl.think_prompt(tokenizer, spec, study.question_prompt(item, 3), lead)
    asked = pinned if seam else pinned[:-1]
    require(rs.sha_text(asked) == rec['prompt_sha'], 'the rebuilt request is not the request of the record')
    own, n = cl.own_text(rec, tokenizer, stops)
    return dict(prefix=lead + seam + own, own=own, own_tokens=n, planned=asked + own)


def close(models, cfg, item, receiver, rec, source, caps):
    model = models[receiver]
    r = rebuild(rec, source, item, model.tokenizer, model.spec, cl.stops_of(model.tokenizer), caps)
    closer = cl.ThinkCloser(model.tokenizer)
    with sr.force_steps(model, closer):
        row = gr.generate(models, cfg, item, receiver, r['prefix'], None, 'direct')
    require(closer.prefix_size is not None and closer.forced == 1, 'the closer did not see the generation once')
    require(row['sent'] and row['trace_tokens'] == 0 and row['termination'] == 'natural'
            and row['prompt_sha'] == rs.sha_text(r['planned']),
            'the forced close is not the first new token of the rebuilt request')
    return dict(row, provider=rec['provider'], step=rec.get('step'), cells=rec.get('cells'),
                prefix_sha=rec['prefix_sha'], completes=rec['record_digest'], original_key=rec['key'],
                original_prompt_sha=rec['prompt_sha'], own_tokens=r['own_tokens'], own_sha=rs.sha_text(r['own']),
                forced_close=closer.forced)


def caps_of(name, dataset):
    return fm.CAPS[dataset] if name == fm.STORE.name else CAPS


CAPS = fr.CAPS  # the caps of followup_run.py, before prefix_of sets those of a dataset


def records(name, model):
    home = HERE/(name + '-close')
    p = json.loads(json.dumps(dict(
        version=VERSION, source=name, rule=cl.RULE, closer=cl.ThinkCloser.__doc__,
        source_fingerprint=study.read_json(HERE/name/'protocol.json')['fingerprint'],
        files={n: study.sha(HERE.parent/n) for n in fr.PINNED + ('review-1213/close_replay.py',)})))
    fingerprint, manifest = study.digest(p), home/'protocol.json'
    if manifest.exists():
        require(study.read_json(manifest)['fingerprint'] == fingerprint, 'the plan of this folder changed')
    else:
        home.mkdir(parents=True, exist_ok=True)
        study.atomic_json(manifest, dict(plan=p, fingerprint=fingerprint))
    return fr.Records(home/model, fingerprint)


def chosen(name, model):
    store = STORES[name](HERE/name, model)
    return [r for role in ROLES for r in rows_of(store, role) if cl.ended_in_thinking(r)]


def closed_key(rec):
    return ('closed', VERSION) + tuple(rec['key'])


def run(name, model):
    store = records(name, model)
    root = store.root
    root.mkdir(parents=True, exist_ok=True)
    with (root/'worker.lock').open('a') as single:
        fcntl.flock(single, fcntl.LOCK_EX | fcntl.LOCK_NB)
        gr.state(root, 'preparing', model=model)
        items, cfg = setup(name)
        todo, sources = chosen(name, model), sources_of(name)
        with (base.BASE/'.controlled-pilot.lock').open('a+') as gpu:  # a shared lock on NFS needs a readable file
            gr.state(root, 'waiting_for_gpu_lock', model=model, todo=len(todo))
            fcntl.flock(gpu, fcntl.LOCK_SH)
            models, _ = gr.load(cfg, [model])
            made, failures = Counter(), []
            try:
                for rec in todo:
                    if store.read('closed', closed_key(rec)) is not None:
                        continue
                    gr.state(root, 'running', model=model, todo=len(todo), generated=dict(made), failures=failures)
                    try:
                        store.save('closed', closed_key(rec), close(
                            models, cfg, items[rec['item']], model, rec, sources[rec['provider_record']],
                            caps_of(name, rec['dataset'])))
                    except Exception as error:  # nothing is saved for a failed request
                        failures.append(dict(item=rec['item'], key=rec['key'], error=repr(error)[:300]))
                        continue
                    made[rec['dataset']] += 1
                gr.state(root, 'completed_with_failures' if failures else 'completed', model=model, todo=len(todo),
                         generated=dict(made), failures=failures)
            except BaseException as error:
                gr.state(root, 'failed', model=model, error=repr(error), detail=traceback.format_exc())
                raise
            finally:
                for m in models.values():
                    m.close()


def summary(rows, closed):
    """Counts by role, direction, dataset and step or cut: n, rule-bound, closed, plain, ended, missing."""
    cells = defaultdict(Counter)
    for rec in rows:
        s, c, p = cl.outcomes(rec, closed)
        role = rec['key'][0]
        kind = role + (' steps' if rec.get('step') is not None else ' cuts')
        places = [f"step {rec['step']}"] if rec.get('step') is not None else rec.get('cells') or []
        for place in ['all'] + places:
            cells[kind, rec['provider'] + '>' + rec['receiver'], rec['dataset'], place].update(
                n=1, rule=s, closed=bool(c), plain=p, ended=cl.ended_in_thinking(rec), missing=c is None)
    return {'|'.join(k): dict(v) for k, v in sorted(cells.items())}


def report(name):
    rows, closed = [], {}
    for m in study.MODEL_KEYS:
        store = STORES[name](HERE/name, m)
        rows += [r for role in ROLES for r in rows_of(store, role)]
        closed.update({r['completes']: r for r in rows_of(records(name, m), 'closed')})
    out = dict(at=study.now(), closed_records=len(closed), cells=summary(rows, closed))
    study.atomic_json(HERE/(name + '-close')/'report.json', out)
    for k, v in out['cells'].items():
        if k.endswith('|all'):
            print(k, json.dumps(v))


def check(name):
    """No model: how many records meet the rule, and whether each request can be rebuilt exactly."""
    from transformers import AutoTokenizer
    items, _ = setup(name)
    sources, out = sources_of(name), {}
    for m in study.MODEL_KEYS:
        spec = study.MODELS[m]
        tok = AutoTokenizer.from_pretrained(spec.repo, revision=spec.revision)
        stops, todo, ok, bad = cl.stops_of(tok), chosen(name, m), Counter(), Counter()
        for rec in todo:
            try:
                r = rebuild(rec, sources[rec['provider_record']], items[rec['item']], tok, spec, stops,
                            caps_of(name, rec['dataset']))
                cl.chain(tok, items[rec['item']], r['planned'])
            except Exception as error:
                bad[repr(error)[:90]] += 1
                continue
            ok[f"{rec['key'][0]} {rec['dataset']} {rec['provider'][-2:]}>{m[-2:]}"] += 1
        out[m] = dict(ended_in_thinking=len(todo), rebuilt=dict(ok), failed=dict(bad))
    print(json.dumps(out, ensure_ascii=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['check', 'run', 'report'])
    parser.add_argument('store', choices=sorted(STORES))
    parser.add_argument('model', nargs='?', choices=study.MODEL_KEYS)
    args = parser.parse_args()
    if args.action == 'run':
        require(args.model is not None, 'name the model')
        run(args.store, args.model)
    else:
        {'check': check, 'report': report}[args.action](args.store)
