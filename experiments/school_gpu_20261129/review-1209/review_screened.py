"""정답 노출 전 (answer-screened) version of the review run (user decision, 12/10).

review_continue.py gave the receiver the original fixed cuts. In 196 of the 420 AIME cells, that prefix
already contains the provider's answer as text. The reported condition is 정답 노출 전: the provider's
reasoning is cut right before the answer first appears. The earlier fixed_receiver_on run has this
condition as screened replays in paired-dispatch-1130-r1. Each cell there has a screening action:

* keep: no answer in the prefix, so the screened prefix is the original prefix. The review row is the
  original-prefix row. It is read from review-1209 when that run already finished it, otherwise run here.
* cut: the screened replay used an earlier prefix. Here the receiver gets that exact prefix plus the same
  review cue. The request must equal the earlier screened request with only the cue added: same question
  turn, same prefix, same seed and sampling. The provider time to that cut is the earlier screened
  replay's measured donor time. Cells whose screened prompt is identical share one measured request.
* no_delivery: the provider had no usable prefix; recorded as not delivered, as before.

Pass 1 covers all 420 cells in the 정답 노출 전 condition, item by item. Pass 2 then runs the remaining
original (answer-visible) prefixes of the cut cells as a reference, exactly as review_continue.py would.
New rows are written under review-1209/screened/ and the rows of review-1209 are only read.
"""
import argparse
import csv
import fcntl
import gzip
import hashlib
import json
import os
import sys
import traceback
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import review_continue as rc
from review_continue import (ARM, FIXED, MODEL_KEYS, PHASE, ReviewStudy, cost, cue_for, generation_metrics,
                             other, require, residency, reviewed_prefix, stage_counts)

base, study = rc.base, rc.study
SCREENED = 'review_receiver_on_screened'
STORE = HERE/'screened'
DISPATCH = rc.V7.parent/'paired-dispatch-1130-r1'
PRIORITY_RESULTS = rc.V7/'priority-1129'/'results'
TIMINGS = ('measured_token_timestamp_plus_receiver', 'measured_donor_prefix_plus_continuation_receiver')


def sha_text(text):
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def read_gz(path):
    with gzip.open(path, 'rt', encoding='utf8') as f:
        return json.load(f)


def screened_pairs(dispatch=DISPATCH, datasets=rc.DATASETS):
    """fixed_receiver_on screening decisions keyed (item, provider, method, level)."""
    out = {}
    for path in sorted((dispatch/'pairs').glob('*.json')):
        pair = json.loads(path.read_text(encoding='utf-8'))
        k = pair['key']
        if k[0] != FIXED or k[7] != 'on' or k[2].split('/')[0] not in datasets:
            continue
        cell = (k[2], k[4], k[1], int(k[6]))
        require(k[3] == 17 and k[5] == other(k[4]) and cell not in out, 'unexpected screened pair '+path.name)
        require(pair['action'] in ('keep', 'cut', 'no_delivery'), 'unknown screening action '+path.name)
        out[cell] = dict(pair, file=path.name)
    return out


def original_prompt(baseline_row, source_ref, results=PRIORITY_RESULTS):
    """The fixed_receiver_on request for this cell (same prefix, no cue)."""
    raw = read_gz(results/baseline_row['raw_file'])
    require(raw['record_digest'] == baseline_row['row_digest'] and raw['source_ref'] == source_ref,
            'fixed_receiver_on record changed')
    return raw['receiver_raw']['stages'][0]['prompt'] if raw.get('delivered') else None


def screened_point(pair, original, prompt_before, dispatch=DISPATCH):
    """The exact 정답 노출 전 prefix of the earlier screened replay, re-verified against the original cut."""
    k = pair['key']
    require(pair['action'] == 'cut' and pair['corrected_delivered'] and pair.get('receiver_file'),
            'not a delivered screened cut')
    rec = read_gz(dispatch/pair['receiver_file'])
    require(rec['record_digest'] == pair['receiver_record'] and
            (rec['item'], rec['provider'], rec['receiver'], rec['arm'], rec['seed']) == (k[2], k[4], k[5], 'on', 17),
            'screened request identity changed')
    stage = rec['raw']['stages'][0]
    prompt = stage['prompt']
    require(stage['model'] == k[5], 'screened request went to another model')
    require(sha_text(prompt) == rec['prompt_sha'] and prompt.count('<think>\n') == 1 and prompt.endswith('\n'),
            'screened prompt changed')
    head, rest = prompt.split('<think>\n')
    text = rest[:-1]
    require(bool(text.strip()) and sha_text(text) == pair['cut_sha'], 'screened cut text changed')
    require(bool(original.get('text')) and prompt_before == head+'<think>\n'+original['text']+'\n',
            'screened request does not share the question and template of the original request')
    n = pair['prefix_tokens']
    require(original['text'].startswith(text) and len(text) < len(original['text']) and 0 < n < original['n'],
            'screened cut is not an earlier point of the original prefix')
    donor = pair['seconds'] - pair['receiver_seconds']
    require(pair.get('timing') in TIMINGS and donor > 0, 'screened donor timing missing')
    point = dict(text=text, n=n, cost=cost(original['cost']['input'], n, donor))
    ref = dict(prompt=prompt, seed=stage['seed'], sampling=stage['sampling'], model=stage['model'],
               timing=pair['timing'], pair_file=pair['file'], previous_record=pair['receiver_record'],
               previous_answer=pair['corrected_answer'], previous_correct=bool(pair['corrected_correct']),
               previous_receiver_seconds=pair['receiver_seconds'],
               previous_receiver_output=stage_counts(rec['raw']['stages'])[1])
    return point, ref


class ScreenedStudy(ReviewStudy):
    def receive_screened(self, method, item, provider, level, point, ref, full_source_cost, source_ref, reason,
                         reuse=None):
        """ReviewStudy.receive on the screened prefix; the request must be the earlier screened one plus the cue."""
        receiver = other(provider)
        key = (SCREENED, method, item['id'], 17, provider, receiver, level, ARM, source_ref)
        old = self.store.read('results', key)
        if old:
            return self.compact(old)
        text = point['text']
        prefix = reviewed_prefix(text, provider)
        expected = ref['prompt'][:-1] + cue_for(provider) + '\n'
        self.notify(task='receive', phase=SCREENED, method=method, item=item['id'], provider=provider, level=level,
                    arm=ARM, reuse=bool(reuse))
        if reuse is not None:
            require(reuse['receiver'] == receiver and reuse['prefix_text'] == text and
                    reuse['receiver_raw']['stages'][0]['prompt'] == expected, 'reused request differs')
            res, speed, where, reused_from = reuse['receiver_raw'], reuse['speed'], reuse['residency'], reuse['key']
        else:
            where = residency(self.models)
            res = study.solve(self.models[receiver], item, self.configs[item['dataset']], 'full', prefix)
            speed, reused_from = generation_metrics(res['stages']), None
        exposure = None
        if res['stages']:
            st = res['stages'][0]
            require(st['prompt'] == expected and st['prompt'].endswith('<think>\n'+prefix+'\n'),
                    'screened request is not the earlier screened request plus the review cue')
            require(st['seed'] == ref['seed'] and st['sampling'] == ref['sampling'] and st['model'] == receiver == ref['model'],
                    'screened request seed, sampling or model differs from the earlier screened request')
            exposure = study.exposure_audit(text, item['answer'], item['kind'])
        pred = res['evaluation'].get('answer')
        inp, out = stage_counts(res['stages'])
        rx = cost(inp, out, res['seconds'])
        status = res['status']
        event = ('receiver_context_or_format_failure' if status != 'completed' else
                 'receiver_correct' if res['evaluation'].get('correct') else 'incorrect_answer_mechanism_unresolved')
        added = (res.get('additional_trace') or {}).get('text', '')
        math_errors = study.arithmetic_disagreements(added)
        if math_errors and event == 'incorrect_answer_mechanism_unresolved':
            event = 'explicit_integer_equality_disagreement_in_receiver_output'
        src = point['cost']
        row = dict(phase=SCREENED, method=method, dataset=item['dataset'], item=item['id'], seed=17, provider=provider,
                   receiver=receiver, level=level, arm=ARM, review_cue=cue_for(provider), source_ref=source_ref,
                   prefix_prepared=True, delivered=bool(res['stages']), status=status, source_stop=reason,
                   source_full=full_source_cost, source_at_boundary=src, receiver_cost=rx,
                   cost_to_boundary=rc.combined(src, rx), cost_including_full_donor=rc.combined(full_source_cost, rx),
                   prefix_tokens=point['n'], prefix_text=text, predicted=pred, official_answer=item['answer'],
                   correct=bool(status == 'completed' and res['evaluation'].get('correct')),
                   receiver_raw=res, observed=event, exposure=exposure, arithmetic_evidence=math_errors,
                   internal_cause=None, speed=speed, residency=where, model_load_seconds=self.load_seconds,
                   screened={k: v for k, v in ref.items() if k != 'prompt'} | dict(prompt_sha=sha_text(ref['prompt'])),
                   reused_from=reused_from)
        return self.compact(self.store.save('results', key, row))

    @staticmethod
    def compact(row):
        out = ReviewStudy.compact(row)
        scr = row.get('screened') or {}
        out.update(previous_screened_correct=scr.get('previous_correct'),
                   previous_screened_receiver_seconds=scr.get('previous_receiver_seconds'),
                   donor_timing=scr.get('timing'), reused_from=json.dumps(row.get('reused_from')) if row.get('reused_from') else '')
        return out


def baseline_rows(path=rc.BASELINE):
    return rc.baseline_on(path)


def cell_plan(saved, index, previous, pairs, baseline, item, provider, method, level):
    """Everything one cell needs, verified, without a model: the screening action and its prefix."""
    point, full_cost, source_ref, stop = rc.saved_point(saved, item, provider, method, level, index)
    pair = pairs.get((item['id'], provider, method, level))
    require(pair is not None, 'screening decision missing for '+str((item['id'], provider, method, level)))
    require(pair['key'][8] == source_ref, 'screening decision belongs to another source')
    old = baseline.get((item['id'], provider, method, int(level)))
    require(old is not None and old['source_ref'] == source_ref, 'fixed_receiver_on row missing')
    key = (PHASE, method, item['id'], 17, provider, other(provider), level, ARM, source_ref)
    done = previous.store.read('results', key)
    cell = dict(item=item, provider=provider, method=method, level=level, point=point, full_cost=full_cost,
                source_ref=source_ref, stop=stop, action=pair['action'], original_key=key,
                previous_review=previous.compact(done) if done else None,
                previous_on_correct=old['correct'] == 'True',
                previous_screened_correct=bool(pair['corrected_correct'] if pair['action'] == 'cut'
                                               else pair['original_correct']))
    if pair['action'] == 'cut':
        before = original_prompt(old, source_ref)
        cell['screened_point'], cell['screened_ref'] = screened_point(pair, point, before)
        audit = study.exposure_audit(cell['screened_point']['text'], item['answer'], item['kind'])
        require(not audit.get('gold_selection_candidate'), 'screened prefix still shows the answer')
    else:
        require(pair['action'] == 'keep' or not point.get('text'), 'no_delivery cell has a prefix')
    return cell


def original_row(fresh, cell):
    if cell['previous_review'] is not None:
        return dict(cell['previous_review'], store='review-1209')
    c = cell
    return dict(fresh.receive(PHASE, c['method'], c['item'], c['provider'], c['level'], 'on', c['point'],
                              c['full_cost'], c['source_ref'], c['stop']), store='screened')


def screened_row(fresh, cell, memo):
    c = cell
    expected = c['screened_ref']['prompt'][:-1] + cue_for(c['provider']) + '\n'
    tag = (other(c['provider']), sha_text(expected))
    row = fresh.receive_screened(c['method'], c['item'], c['provider'], c['level'], c['screened_point'],
                                 c['screened_ref'], c['full_cost'], c['source_ref'], c['stop'], reuse=memo.get(tag))
    if tag not in memo and row['delivered']:
        memo[tag] = fresh.store.read('results', (SCREENED, c['method'], c['item']['id'], 17, c['provider'],
                                                 other(c['provider']), c['level'], ARM, c['source_ref']))
    return dict(row, store='screened')


def label(row, cell, condition):
    return dict(row, condition=condition, screening=cell['action'],
                previous_on_correct=cell['previous_on_correct'] if condition == 'original' else None,
                previous_screened_correct=cell['previous_screened_correct'] if condition == 'screened' else None)


def plan(signature_of_saved, previous_fingerprint, pairs):
    p = dict(phase=SCREENED, arm=ARM, base_phase=PHASE, datasets=list(rc.DATASETS), seed=17, cues=rc.CUES,
             condition='정답 노출 전: keep cells use the original prefix, cut cells the earlier screened prefix',
             order='pass 1: all cells in the screened condition, item by item; pass 2: original prefixes of cut cells',
             reuse='identical screened requests share one measured request; earlier review-1209 rows are read, not rerun',
             saved_protocol=signature_of_saved, previous_review_protocol=previous_fingerprint,
             screening=study.digest(sorted((p_['file'], p_['action'], p_.get('cut_sha'), p_.get('receiver_record'))
                                           for p_ in pairs.values())),
             files={n: study.sha(HERE/n) for n in ('review_continue.py', 'review_screened.py')})
    p = json.loads(json.dumps(p))
    return p, study.digest(p)


def csv_union(path, rows):
    """study.csv_write with the union of the row fields (screened rows carry a few extra fields)."""
    names = list(dict.fromkeys(k for r in rows for k in r))
    tmp = path.with_suffix('.tmp')
    with tmp.open('w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=names)
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)


def write_report(folder, rows, finished):
    for name, cond in (('screened', 'screened'), ('original', 'original')):
        part = [r for r in rows if r['condition'] == cond]
        if part:
            csv_union(folder/(name+'-results.csv'), part)
        groups = defaultdict(list)
        for r in part:
            groups[(r['provider'], r['receiver'], r['method'], int(r['level']))].append(r)
        prev = 'previous_screened_correct' if cond == 'screened' else 'previous_on_correct'
        summary = []
        for k, vs in sorted(groups.items()):
            sent = [r for r in vs if r['delivered']]
            tps = [r['receiver_tokens_per_second'] for r in sent if r.get('receiver_tokens_per_second')]
            summary.append(dict(provider=k[0], receiver=k[1], method=k[2], level=k[3], n=len(vs), delivered=len(sent),
                                screened_cut=sum(r['screening'] == 'cut' for r in vs),
                                answer_visible_in_prefix=sum(bool(r['answer_exposure_candidate']) for r in sent),
                                review_correct=sum(bool(r['correct']) for r in vs),
                                previous_correct=sum(bool(r[prev]) for r in vs),
                                mean_latency_seconds=rc._mean(r['seconds'] for r in vs),
                                mean_receiver_seconds=rc._mean(r['receiver_seconds'] for r in sent),
                                mean_receiver_output_tokens=rc._mean(r['receiver_output'] for r in sent),
                                median_receiver_tokens_per_second=median(tps) if tps else None,
                                all_requests_both_models_resident=all(r.get('both_resident') for r in sent)))
        if summary:
            csv_union(folder/(name+'-summary.csv'), summary)
    study.atomic_json(folder/'status.json', dict(finished=finished, rows=len(rows), at=study.now(), phase=SCREENED))


def state(label_, **fields):
    study.atomic_json(STORE/'status.json', dict(state=label_, pid=os.getpid(), at=study.now(), phase=SCREENED, **fields))


def prepare():
    data, cfg, _, original = base.setup()
    previous_fp = study.read_json(rc.ROOT/'protocol.json')['fingerprint']
    pairs = screened_pairs()
    saved = study.Study(base.HERE, base.ARCHIVE, data, cfg, original, (), {})
    previous = ReviewStudy(rc.ROOT, base.ARCHIVE, data, cfg, previous_fp, (), {})  # read only
    index = rc.original_index(saved, FIXED)
    baseline = baseline_rows()
    cells = []
    for ds in rc.DATASETS:
        items = {i['id']: i for i in data[ds]}
        for item_id in rc.order(items):
            for provider, method, level in rc.cohort(items[item_id]):
                cells.append(cell_plan(saved, index, previous, pairs, baseline, items[item_id], provider, method, level))
    return data, cfg, original, previous_fp, pairs, cells


def check():
    _, _, original, previous_fp, pairs, cells = prepare()
    actions = Counter(c['action'] for c in cells)
    unique = {(other(c['provider']), sha_text(c['screened_ref']['prompt'])) for c in cells if c['action'] == 'cut'}
    keep_left = sum(c['action'] != 'cut' and c['previous_review'] is None for c in cells)
    cut_original_left = sum(c['action'] == 'cut' and c['previous_review'] is None for c in cells)
    p, signature = plan(original, previous_fp, pairs)
    print(json.dumps(dict(cells=len(cells), actions=actions, unique_screened_requests=len(unique),
                          keep_or_empty_cells_to_run=keep_left, original_cut_cells_to_run=cut_original_left,
                          previous_review_rows=sum(c['previous_review'] is not None for c in cells),
                          fingerprint=signature), ensure_ascii=False))


def run():
    STORE.mkdir(exist_ok=True)
    with (rc.ROOT/'worker.lock').open('a') as old_single, (STORE/'worker.lock').open('a') as single:
        fcntl.flock(old_single, fcntl.LOCK_EX | fcntl.LOCK_NB)  # the original-prefix run must not be running
        fcntl.flock(single, fcntl.LOCK_EX | fcntl.LOCK_NB)
        data, cfg, original, previous_fp, pairs, cells = prepare()
        p, signature = plan(original, previous_fp, pairs)
        manifest = STORE/'protocol.json'
        if manifest.exists():
            require(study.read_json(manifest) == dict(plan=p, fingerprint=signature),
                    'screened protocol changed; use a new folder')
        else:
            study.atomic_json(manifest, dict(plan=p, fingerprint=signature))
        folder = STORE/'stages'/SCREENED
        folder.mkdir(parents=True, exist_ok=True)
        with (base.BASE/'.controlled-pilot.lock').open('a') as gpu:
            state('waiting_for_gpu_lock')
            fcntl.flock(gpu, fcntl.LOCK_EX)
            state('loading_models')
            models, seconds = rc.load_models(cfg)
            try:
                fresh = ScreenedStudy(STORE, base.ARCHIVE, data, cfg, signature, (), models, load_seconds=seconds)
                rows = run_cells(fresh, cells, folder, seconds)
                state('completed', rows=len(rows))
            except BaseException as error:
                state('failed', error=repr(error), detail=traceback.format_exc())
                raise
            finally:
                for m in models.values():
                    m.close()


def run_cells(fresh, cells, folder, seconds=None):
    """Pass 1 (정답 노출 전, item by item), then pass 2 (original prefixes that show the answer)."""
    memo, rows = {}, []
    by_item = defaultdict(list)
    for c in cells:
        by_item[c['item']['id']].append(c)
    for item_id, group in by_item.items():
        state('running', pass_=1, item=item_id, rows=len(rows), load_seconds=seconds)
        for c in group:
            row = screened_row(fresh, c, memo) if c['action'] == 'cut' else original_row(fresh, c)
            rows.append(label(row, c, 'screened'))
            if c['action'] != 'cut':
                rows.append(label(row, c, 'original'))
        write_report(folder, rows, finished=False)
    for item_id, group in by_item.items():
        state('running', pass_=2, item=item_id, rows=len(rows), load_seconds=seconds)
        for c in group:
            if c['action'] == 'cut':
                rows.append(label(original_row(fresh, c), c, 'original'))
        write_report(folder, rows, finished=False)
    n = len(cells)
    require(sum(r['condition'] == 'screened' for r in rows) == n == rc.PER_ITEM*len(by_item)
            and sum(r['condition'] == 'original' for r in rows) == n, 'incomplete screened cohort')
    write_report(folder, rows, finished=True)
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['check', 'run'])
    args = parser.parse_args()
    check() if args.action == 'check' else run()
