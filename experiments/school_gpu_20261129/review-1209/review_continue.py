"""Receiver-reviewed continuation (12/9 feedback): same saved prefixes as fixed_receiver_on, plus a
provider-specific review cue at the end of the received reasoning.

The receiver keeps thinking ON and continues inside the same open <think>, with the same seed, budget
and sampling as fixed_receiver_on. The only change from that run is the cue appended after the
provider's prefix:

* Both: first check whether the reasoning so far heads in the right direction for the problem; if it
  is correct, take it over and continue; if not, find where it went wrong, redo from there and answer.
* 4B -> 8B: the smaller model wrote the prefix, so the 8B checks each step carefully.
* 8B -> 4B: the larger model wrote the prefix, so the 4B checks briefly, since it is most likely right.

The cue is written as the receiver's own thought and ends mid-sentence; see CUE_SELECTION for why.

Every row also records latency (provider time to the cut plus receiver request time), receiver
tokens/sec, prefill time, and where both models sit in GPU memory at request time. Both models are
loaded once at start, one per GPU, and are never unloaded, so no model switch happens between the
provider and the receiver; the one-time load time per model is recorded for reference.
"""
import argparse
import csv
import fcntl
import json
import os
import sys
import time
import traceback
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

ROOT = Path(__file__).resolve().parent
V7 = ROOT.parent
sys.path[:0] = [str(V7), str(V7/'priority-1129')]
import run_study as base
import study
from continue_saved import FIXED, original_index
from study import (
    CAPS,
    MODEL_KEYS,
    RATIOS,
    Study,
    combined,
    cost,
    other,
    require,
    source_key,
    stage_counts,
)

PHASE = 'review_receiver_on'
ARM = 'review_v3'
DATASETS = ('aime2025',)
CANARY = ('aime2025/test/9',)
SMALL, LARGE = MODEL_KEYS
CUES = {
    # provider -> text appended after the provider's prefix inside the receiver's open <think>.
    # The user's wording (12/9): check the direction against the problem, keep it if right, otherwise
    # find the error and redo from there. It ends mid-sentence so the receiver starts checking.
    SMALL: ("\n\nBefore continuing, let me first check whether the reasoning so far has been heading in the "
            "right direction for this problem, checking each step carefully. If it is correct, I will take "
            "it over and continue from where it stopped. If it is wrong, I will find where it went wrong, "
            "redo the reasoning from that point, and then give the answer. Checking it against the problem, "
            "first,"),
    LARGE: ("\n\nBefore continuing, let me first briefly check whether the reasoning so far has been heading "
            "in the right direction for this problem; it is most likely right. If it is correct, I will take "
            "it over and continue from where it stopped. If it is wrong, I will find where it went wrong, "
            "redo the reasoning from that point, and then give the answer. Checking it against the problem, "
            "first,"),
}
CUE_SELECTION = (
    'review_v1 (a finished sentence saying a smaller/stronger model wrote the prefix) made the 8B receiver '
    'close its thinking at the first token on all seven 4B prefixes of the AIME Q9 canary (cue-v1-canary/). '
    'In a 200-token probe on Q9, Q0 and Q1 (online 8192, offline 50, both directions; probe/) the receiver '
    'kept thinking in 3/12 cells with v1, 9/12 with v1 ending mid-sentence, 7/12 and 10/12 with a provider '
    'note in the user turn, 11/12 with a plain self-check cue (review_v2, stopped after its first canary '
    'row; cue-v2-canary-stopped/), 2/12 with the user-proposed wording ending in a full stop, and 12/12 '
    'with the same wording ending mid-sentence, used here.')
BASELINE = V7/'priority-1129'/'stages'/FIXED/'paired-results.csv'
PER_ITEM = 2 * (3 + len(RATIOS))  # two directions x (three online caps + four offline ratios)


def cue_for(provider):
    require(provider in CUES, 'unknown provider '+str(provider))
    return CUES[provider]


def reviewed_prefix(text, provider):
    require(bool(text and text.strip()), 'empty prefix')
    return text + cue_for(provider)


def generation_metrics(stages):
    """Per-request speed from the pinned backend's own timers."""
    out = []
    for s in stages:
        g = s['generation']
        gen = g.get('generation_seconds') or 0.0
        pre = g.get('first_forward_seconds') or 0.0
        n = g.get('output_tokens') or 0
        out.append(dict(model=s.get('model'), input_tokens=g.get('input_tokens'), output_tokens=n,
                        generation_seconds=gen, prefill_seconds=pre, request_seconds=s.get('request_seconds'),
                        tokens_per_second=(n/gen) if gen > 0 else None,
                        decode_tokens_per_second=((n-1)/(gen-pre)) if n > 1 and gen > pre else None,
                        peak_allocated_bytes=g.get('peak_allocated_bytes')))
    return out


def residency(models):
    """Which models are on which GPU right before the receiver request (both stay loaded all run)."""
    import torch
    state = {}
    for key, m in models.items():
        device = m.metadata.get('device')
        free, total = torch.cuda.mem_get_info(device)
        state[key] = dict(device=device, loaded=getattr(m, 'model', None) is not None,
                          allocated_bytes=torch.cuda.memory_allocated(device),
                          reserved_bytes=torch.cuda.memory_reserved(device),
                          device_used_bytes=total-free, device_total_bytes=total)
    return dict(models=state, both_resident=len(state) == 2 and all(v['loaded'] for v in state.values()),
                separate_devices=len({v['device'] for v in state.values()}) == 2,
                switch='none: both models stay loaded; no load or unload between provider and receiver')


class ReviewStudy(Study):
    def __init__(self, *args, load_seconds=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.load_seconds = dict(load_seconds or {})

    def receive(self, phase, method, item, provider, level, arm, boundary, full_source_cost, source_ref, reason):
        """Study.receive for arm 'on', with the review cue after the prefix and the speed/memory fields."""
        require(arm == 'on' and phase == PHASE, 'unexpected arm or phase')
        receiver = other(provider)
        key = (PHASE, method, item['id'], 17, provider, receiver, level, ARM, source_ref)
        old = self.store.read('results', key)
        if old:
            return self.compact(old)
        ok = bool(boundary and boundary.get('text'))
        src = boundary['cost'] if ok else full_source_cost
        self.notify(task='receive', phase=PHASE, method=method, item=item['id'], provider=provider, level=level, arm=ARM)
        pred = exposure = where = None
        speed = []
        if ok:
            text = boundary['text']
            prefix = reviewed_prefix(text, provider)
            where = residency(self.models)
            res = study.solve(self.models[receiver], item, self.configs[item['dataset']], 'full', prefix)
            if res['stages']:
                prompt = res['stages'][0]['prompt']
                require(prompt.endswith('<think>\n'+prefix+'\n'),
                        'receiver template did not keep the prefix, the review cue and open thinking')
                exposure = study.exposure_audit(text, item['answer'], item['kind'])
            pred = res['evaluation'].get('answer')
            inp, out = stage_counts(res['stages'])
            rx = cost(inp, out, res['seconds'])
            speed = generation_metrics(res['stages'])
            status = res['status']
            event = ('receiver_context_or_format_failure' if status != 'completed' else
                     'receiver_correct' if res['evaluation'].get('correct') else 'incorrect_answer_mechanism_unresolved')
        else:
            res = None
            status = 'not_delivered'
            event = (boundary or {}).get('error') or reason or 'no_usable_boundary'
            rx = cost(0, 0, 0)
        added = (res.get('additional_trace') or {}).get('text', '') if res else ''
        math_errors = study.arithmetic_disagreements(added)
        if math_errors and event == 'incorrect_answer_mechanism_unresolved':
            event = 'explicit_integer_equality_disagreement_in_receiver_output'
        row = dict(phase=PHASE, method=method, dataset=item['dataset'], item=item['id'], seed=17, provider=provider,
                   receiver=receiver, level=level, arm=ARM, review_cue=cue_for(provider), source_ref=source_ref,
                   prefix_prepared=ok, delivered=bool(ok and res and res['stages']), status=status,
                   source_stop=reason, source_full=full_source_cost, source_at_boundary=src, receiver_cost=rx,
                   cost_to_boundary=combined(src, rx), cost_including_full_donor=combined(full_source_cost, rx),
                   prefix_tokens=boundary.get('n') if ok else 0, prefix_text=boundary['text'] if ok else None,
                   predicted=pred, official_answer=item['answer'],
                   correct=bool(res and status == 'completed' and res['evaluation'].get('correct')),
                   receiver_raw=res, observed=event, exposure=exposure, arithmetic_evidence=math_errors,
                   internal_cause=None, speed=speed, residency=where, model_load_seconds=self.load_seconds)
        return self.compact(self.store.save('results', key, row))

    @staticmethod
    def compact(row):
        out = Study.compact(row)
        sp = (row.get('speed') or [{}])[0]
        where = row.get('residency') or {}
        flags = (row.get('receiver_raw') or {}).get('flags') or []
        out.update(receiver_seconds=row['receiver_cost']['seconds'], receiver_output=row['receiver_cost']['output'],
                   source_seconds=row['source_at_boundary']['seconds'],
                   receiver_tokens_per_second=sp.get('tokens_per_second'),
                   receiver_decode_tokens_per_second=sp.get('decode_tokens_per_second'),
                   receiver_prefill_seconds=sp.get('prefill_seconds'),
                   receiver_peak_allocated_bytes=sp.get('peak_allocated_bytes'),
                   both_resident=where.get('both_resident'), separate_devices=where.get('separate_devices'),
                   receiver_flags=';'.join(flags))
        return out


def load_models(configs):
    """study.load_models with the one-time load time recorded per model."""
    cfg = configs[study.DATA[0]]
    models, seconds = {}, {}
    try:
        for m in MODEL_KEYS:
            t = time.perf_counter()
            mdl = study.create_backend('transformers', study.MODELS[m], cfg['devices'][m], cfg['dtype'])
            seconds[m] = time.perf_counter() - t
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


def plan(signature_of_saved):
    p = dict(phase=PHASE, arm=ARM, datasets=list(DATASETS), canary=list(CANARY), seed=17,
             directions=[SMALL+'->'+LARGE, LARGE+'->'+SMALL], caps={d: CAPS[d] for d in DATASETS}, ratios=RATIOS,
             cues=CUES, cue_selection=CUE_SELECTION, receiver_thinking='on, same open <think>, budget full, same seed as fixed_receiver_on',
             source='same committed prefixes, cut points and provider timing as fixed_receiver_on (original cuts)',
             saved_protocol=signature_of_saved, comparison='fixed_receiver_on arm on (same prefix, no cue)',
             metrics=['latency seconds (provider to cut + receiver request)', 'receiver tokens/sec',
                      'prefill seconds', 'GPU residency per request', 'model load seconds at start'],
             files={n: study.sha(ROOT/n) for n in ('review_continue.py',)})
    p = json.loads(json.dumps(p))  # tuples become lists, so the saved protocol.json compares equal
    return p, study.digest(p)


def order(items_by_id):
    """Canary first, then the remaining items in their original order."""
    require(all(i in items_by_id for i in CANARY), 'canary item missing')
    return list(CANARY) + [i for i in items_by_id if i not in CANARY]


def cohort(item):
    for provider in MODEL_KEYS:
        for method, values in (('online', CAPS[item['dataset']]), ('offline', RATIOS)):
            for level in values:
                yield provider, method, level


def state(label, **fields):
    study.atomic_json(ROOT/'status.json', dict(state=label, pid=os.getpid(), at=study.now(), phase=PHASE, **fields))


def run(only_canary=False):
    data, cfg, _, original = base.setup()
    p, signature = plan(original)
    manifest = ROOT/'protocol.json'
    if manifest.exists():
        require(study.read_json(manifest) == dict(plan=p, fingerprint=signature), 'review protocol changed; use a new folder')
    else:
        study.atomic_json(manifest, dict(plan=p, fingerprint=signature))
    folder = ROOT/'stages'/PHASE
    folder.mkdir(parents=True, exist_ok=True)
    with (ROOT/'worker.lock').open('a') as single:
        fcntl.flock(single, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with (base.BASE/'.controlled-pilot.lock').open('a') as gpu:
            state('waiting_for_gpu_lock')
            fcntl.flock(gpu, fcntl.LOCK_EX)
            state('loading_models')
            models, seconds = load_models(cfg)
            try:
                saved = Study(base.HERE, base.ARCHIVE, data, cfg, original, (), models)
                fresh = ReviewStudy(ROOT, base.ARCHIVE, data, cfg, signature, (), models, load_seconds=seconds)
                index = original_index(saved, FIXED)
                rows = []
                for ds in DATASETS:
                    items = {i['id']: i for i in data[ds]}
                    for item_id in order(items):
                        if only_canary and item_id not in CANARY:
                            continue
                        state('running', canary=only_canary, item=item_id, rows=len(rows), load_seconds=seconds)
                        item = items[item_id]
                        for provider, method, level in cohort(item):
                            rows.append(receiver_row(saved, fresh, item, provider, method, level, index))
                        write_report(folder, rows, finished=False)
                expected = (len(CANARY) if only_canary else sum(len(data[d]) for d in DATASETS)) * PER_ITEM
                require(len(rows) == expected and len({(r['item'], r['provider'], r['method'], r['level'])
                                                       for r in rows}) == expected, 'incomplete review cohort')
                write_report(folder, rows, finished=not only_canary)
                state('canary_done' if only_canary else 'completed', rows=len(rows))
            except BaseException as error:
                state('failed', error=repr(error), detail=traceback.format_exc())
                raise
            finally:
                for m in models.values():
                    m.close()


def receiver_row(saved, fresh, item, provider, method, level, index):
    """continue_saved.receiver_row for one fixed cut: re-check the saved link, then run the reviewed receiver."""
    point, full_cost, source_ref, stop = saved_point(saved, item, provider, method, level, index)
    return fresh.receive(PHASE, method, item, provider, level, 'on', point, full_cost, source_ref, stop)


def saved_point(saved, item, provider, method, level, index):
    """The exact prefix, cut cost and source link that fixed_receiver_on used for this cut, re-verified."""
    arms = index[(item['id'], provider, method, level)]
    require('off_B' in arms, 'original reference row missing')
    ref = arms['off_B']
    key = (ref['phase'], method, item['id'], 17, provider, other(provider), level, 'off_B', ref['source_ref'])
    raw = saved.store.read('results', key)
    require(raw and raw['record_digest'] == ref['row_digest']
            and all(v['source_ref'] == raw['source_ref'] for v in arms.values()), 'saved OFF source link changed')
    src = saved.store.read('sources', source_key(method, item, provider, level if method == 'online' else 'full'))
    require(src is not None and src['record_digest'] == raw['source_ref'], 'wrong fixed-cut source')
    point = src['cuts'].get(str(level)) or {}
    require((point.get('text') or None) == raw['prefix_text'], 'saved cut text changed')
    if raw['prefix_prepared']:
        require(point['n'] == raw['prefix_tokens'] and point['cost'] == raw['source_at_boundary'], 'saved cut cost changed')
        point = dict(text=raw['prefix_text'], n=raw['prefix_tokens'], cost=raw['source_at_boundary'])
    else:
        point = dict(error=raw['observed'])
    return point, src['full_cost'], raw['source_ref'], raw['source_stop']


def baseline_on(path=BASELINE):
    """fixed_receiver_on rows (same prefix, same seed, no cue) keyed like this run."""
    out = {}
    if path.exists():
        with path.open(encoding='utf-8-sig') as f:
            for r in csv.DictReader(f):
                if r.get('arm') == 'on':
                    out[(r['item'], r['provider'], r['method'], int(r['level']))] = r
    return out


def _mean(values):
    values = [v for v in values if v is not None]
    return mean(values) if values else None


def write_report(folder, rows, finished, baseline_path=BASELINE):
    old = baseline_on(baseline_path)
    for r in rows:
        p = old.get((r['item'], r['provider'], r['method'], int(r['level'])))
        r.update(previous_on_correct=None if p is None else p['correct'] == 'True',
                 previous_on_seconds=None if p is None else float(p['seconds']),
                 previous_on_tokens=None if p is None else int(p['tokens']),
                 receiver_solo_full_correct=None if p is None else p.get('solo_full_correct') == 'True')
    study.csv_write(folder/'paired-results.csv', rows)
    groups = defaultdict(list)
    for r in rows:
        groups[(r['dataset'], r['provider'], r['receiver'], r['method'], r['level'])].append(r)
    summary = []
    for k, vs in sorted(groups.items(), key=lambda kv: (kv[0][0], kv[0][1], kv[0][3], int(kv[0][4]))):
        sent = [r for r in vs if r['delivered']]
        clean = [r for r in sent if not r['answer_exposure_candidate']]
        paired = [r for r in vs if r['previous_on_correct'] is not None]
        tps = [r['receiver_tokens_per_second'] for r in sent if r.get('receiver_tokens_per_second')]
        summary.append(dict(
            dataset=k[0], provider=k[1], receiver=k[2], method=k[3], level=k[4], n=len(vs), delivered=len(sent),
            review_correct=sum(bool(r['correct']) for r in vs),
            previous_on_correct=sum(bool(r['previous_on_correct']) for r in paired), previous_on_rows=len(paired),
            receiver_solo_full_correct=sum(bool(r['receiver_solo_full_correct']) for r in paired),
            prefix_has_gold_candidate=sum(bool(r['answer_exposure_candidate']) for r in sent),
            review_correct_prefix_without_gold=sum(bool(r['correct']) for r in clean),
            previous_on_correct_prefix_without_gold=sum(bool(r['previous_on_correct']) for r in clean
                                                        if r['previous_on_correct'] is not None),
            prefix_without_gold_rows=len(clean),
            mean_latency_seconds=_mean(r['seconds'] for r in vs),
            previous_on_mean_latency_seconds=_mean(r['previous_on_seconds'] for r in paired),
            mean_source_seconds=_mean(r['source_seconds'] for r in vs),
            mean_receiver_seconds=_mean(r['receiver_seconds'] for r in sent),
            mean_receiver_output_tokens=_mean(r['receiver_output'] for r in sent),
            mean_total_output_tokens=_mean(r['output'] for r in vs),
            mean_tokens_with_input=_mean(r['tokens'] for r in vs),
            previous_on_mean_tokens_with_input=_mean(r['previous_on_tokens'] for r in paired),
            median_receiver_tokens_per_second=median(tps) if tps else None,
            median_receiver_prefill_seconds=(median(r['receiver_prefill_seconds'] for r in sent
                                                    if r.get('receiver_prefill_seconds') is not None)
                                             if any(r.get('receiver_prefill_seconds') is not None for r in sent) else None),
            all_requests_both_models_resident=all(r.get('both_resident') for r in sent)))
    study.csv_write(folder/'summary.csv', summary)
    study.atomic_json(folder/'status.json', dict(finished=finished, rows=len(rows), at=study.now(), phase=PHASE, arm=ARM))
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['plan', 'canary', 'run'])
    args = parser.parse_args()
    if args.action == 'plan':
        data, cfg, _, original = base.setup()
        print(json.dumps(plan(original)[0], ensure_ascii=False, indent=1))
    else:
        run(only_canary=args.action == 'canary')
