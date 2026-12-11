"""Second receiver-reviewed AIME run (12/11): all 420 cells again, receiver thinking ON, with a review
prompt that review-1209/calibrate_review.py measured first.

The first run (review-1209, arm review_v3) chose its cue by one test: does the receiver keep thinking
for 200 tokens. Its audit showed that the receiver did not do what the 12/9 feedback asks for: take
right reasoning over as it is, and find and repair wrong reasoning (see calibrate_review.py). This run
changes the review prompt only. The prompt is one candidate of calibrate_review.CANDIDATES, named on
the command line: a cue in the receiver's thinking, a note in the receiver's question turn, or the
provider's reasoning shown in the question turn.

Everything else is as in review_screened.py:

* the same saved provider prefixes, cut points and provider timing as fixed_receiver_on;
* 정답 노출 전 first (pass 1): keep cells get the original prefix and cut cells the earlier screened
  prefix; pass 2 then runs the original (answer-visible) prefixes of the cut cells as a reference;
* receiver thinking ON, budget 'full' (what is left of the receiver's 40,960-token context), seed 17,
  the same sampling;
* requests with an identical prompt share one measured request;
* every row records latency (provider time to the cut plus the receiver request), receiver tokens/sec,
  prefill time and where both models sit in GPU memory.

Rows are written under review-1211/<candidate>/. review-1209 and its screened store are only read.
"""
import argparse
import fcntl
import json
import os
import sys
import traceback
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/'review-1209'))
import calibrate_review as cal
import review_continue as rc
import review_screened as rs

base, study = rc.base, rc.study
require, other = rc.require, rc.other
PHASE = 'review2_receiver_on'
SCREENED = 'review2_receiver_on_screened'
FILES = ('review-1211/review_rerun.py', 'review-1209/calibrate_review.py', 'review-1209/review_continue.py',
         'review-1209/review_screened.py')


def store_of(candidate):
    return HERE/candidate


def spec_of(candidate):
    require(candidate in cal.CANDIDATES and cal.CANDIDATES[candidate].get('seed', 17) == 17
            and candidate not in ('plain', 'v3'), 'not a review prompt of the calibration: '+str(candidate))
    return cal.CANDIDATES[candidate]


class RerunStudy(rc.ReviewStudy):
    def __init__(self, *args, candidate, **kwargs):
        super().__init__(*args, **kwargs)
        self.candidate, self.spec, self.arm = candidate, spec_of(candidate), 'review_'+candidate

    def build(self, item, provider, text):
        """What the receiver is asked for one received reasoning: (item, text in the open thinking, prompt)."""
        external = self.spec.get('external')
        if external:
            # the cue of an external candidate is the first words of the receiver's own thinking
            asked, prefix = cal.with_note(item, external[provider].format(attempt=text)), self.spec['cue'][provider]
        else:
            asked, prefix = cal.with_note(item, self.spec['note'][provider]), text + self.spec['cue'][provider]
        model = self.models[other(provider)]
        prompt = study.ctl.think_prompt(model.tokenizer, model.spec, study.question_prompt(asked, 3), prefix)
        return asked, prefix, prompt

    def receive_cell(self, phase, cell, point, ref=None, memo=None):
        """One receiver row for `point`, a prefix of this cell.

        `ref` is the earlier screened request when `point` is the 정답 노출 전 prefix of a cut cell. `memo`
        holds the measured requests of this run by (receiver, prompt); an identical request is not sent twice.
        """
        item, provider, method, level = cell['item'], cell['provider'], cell['method'], cell['level']
        receiver = other(provider)
        key = (phase, method, item['id'], 17, provider, receiver, level, self.arm, cell['source_ref'])
        old = self.store.read('results', key)
        if old:
            if memo is not None and old['delivered'] and not old['reused_from']:
                memo.setdefault((receiver, old['prompt_sha']), old)
            return self.compact(old)
        ok = bool(point and point.get('text'))
        external = bool(self.spec.get('external'))
        res = where = exposure = reused_from = sha = room = pred = None
        speed = []
        if ok:
            text = point['text']
            asked, prefix, prompt = self.build(item, provider, text)
            sha = rs.sha_text(prompt)
            reuse = (memo or {}).get((receiver, sha))
            self.notify(task='receive', phase=phase, method=method, item=item['id'], provider=provider, level=level,
                        arm=self.arm, reuse=bool(reuse))
            if reuse is not None:
                require(reuse['receiver'] == receiver and reuse['prefix_text'] == text and reuse['item'] == item['id']
                        and reuse['receiver_raw']['stages'][0]['prompt'] == prompt, 'reused request differs')
                res, speed, where, reused_from = reuse['receiver_raw'], reuse['speed'], reuse['residency'], reuse['key']
            else:
                where = rc.residency(self.models)
                res = study.solve(self.models[receiver], asked, self.configs[item['dataset']], 'full', prefix)
                speed = rc.generation_metrics(res['stages'])
            if res['stages']:
                st = res['stages'][0]
                require(st['prompt'] == prompt and st['model'] == receiver and prompt.count('<think>\n') == 1
                        and prompt.endswith('<think>\n'+(prefix+'\n' if prefix else '')),
                        'receiver request is not the planned one')
                require(st['seed'] == study.case_seed(17, item['id'], self.models[receiver].spec.key),
                        'receiver seed is not the seed of fixed_receiver_on')
                if ref is not None:
                    require(st['seed'] == ref['seed'] and st['sampling'] == ref['sampling'] and receiver == ref['model'],
                            'seed, sampling or model differs from the earlier screened request')
                    if not external and not self.spec['note'][provider]:
                        require(prompt == ref['prompt'][:-1] + self.spec['cue'][provider] + '\n',
                                'screened request is not the earlier screened request plus the cue')
                exposure = study.exposure_audit(text, item['answer'], item['kind'])
                room = (res.get('additional_trace') or {}).get('effective_budget')
            pred = res['evaluation'].get('answer')
            rx = rc.cost(*rc.stage_counts(res['stages']), res['seconds'])
            status = res['status']
            event = ('receiver_context_or_format_failure' if status != 'completed' else
                     'receiver_correct' if res['evaluation'].get('correct') else 'incorrect_answer_mechanism_unresolved')
            src = point['cost']
        else:
            self.notify(task='receive', phase=phase, method=method, item=item['id'], provider=provider, level=level,
                        arm=self.arm, reuse=False)
            status = 'not_delivered'
            event = (point or {}).get('error') or cell['stop'] or 'no_usable_boundary'
            rx, src = rc.cost(0, 0, 0), cell['full_cost']
        added = (res.get('additional_trace') or {}).get('text', '') if res else ''
        math_errors = study.arithmetic_disagreements(added)
        if math_errors and event == 'incorrect_answer_mechanism_unresolved':
            event = 'explicit_integer_equality_disagreement_in_receiver_output'
        screened = None
        if ref is not None:
            screened = {k: v for k, v in ref.items() if k != 'prompt'} | dict(prompt_sha=rs.sha_text(ref['prompt']))
        row = dict(phase=phase, method=method, dataset=item['dataset'], item=item['id'], seed=17, provider=provider,
                   receiver=receiver, level=level, arm=self.arm, candidate=self.candidate,
                   review_cue=self.spec['cue'][provider], review_note=self.spec['note'][provider],
                   review_external=self.spec['external'][provider] if external else '',
                   handed_as='question_turn' if external else 'thinking', source_ref=cell['source_ref'],
                   prefix_prepared=ok, delivered=bool(ok and res['stages']), status=status, source_stop=cell['stop'],
                   source_full=cell['full_cost'], source_at_boundary=src, receiver_cost=rx,
                   cost_to_boundary=rc.combined(src, rx), cost_including_full_donor=rc.combined(cell['full_cost'], rx),
                   prefix_tokens=point['n'] if ok else 0, prefix_text=point['text'] if ok else None,
                   predicted=pred, official_answer=item['answer'],
                   correct=bool(ok and status == 'completed' and res['evaluation'].get('correct')),
                   receiver_raw=res, observed=event, exposure=exposure, arithmetic_evidence=math_errors,
                   internal_cause=None, speed=speed, residency=where, model_load_seconds=self.load_seconds,
                   prompt_sha=sha, room=room, screened=screened, reused_from=reused_from)
        saved = self.store.save('results', key, row)
        if memo is not None and saved['delivered'] and not reused_from:
            memo[(receiver, sha)] = saved
        return self.compact(saved)

    @staticmethod
    def compact(row):
        out = rc.ReviewStudy.compact(row)
        scr = row.get('screened') or {}
        out.update(candidate=row['candidate'], handed_as=row['handed_as'], room=row['room'],
                   previous_screened_receiver_seconds=scr.get('previous_receiver_seconds'),
                   donor_timing=scr.get('timing'),
                   reused_from=json.dumps(row['reused_from']) if row['reused_from'] else '')
        return out


def first_pass_row(fresh, cell, memo):
    """The 정답 노출 전 row of a cell: the screened prefix of a cut cell, otherwise the original prefix."""
    if cell['action'] == 'cut':
        return fresh.receive_cell(SCREENED, cell, cell['screened_point'], cell['screened_ref'], memo)
    return fresh.receive_cell(PHASE, cell, cell['point'], None, memo)


def write_report(folder, rows, finished, candidate):
    rs.write_report(folder, rows, finished)
    study.atomic_json(folder/'status.json', dict(finished=finished, rows=len(rows), at=study.now(), phase=SCREENED,
                                                 candidate=candidate))


def state(store, label, **fields):
    study.atomic_json(store/'status.json', dict(state=label, pid=os.getpid(), at=study.now(), phase=SCREENED, **fields))


def run_cells(fresh, cells, folder, seconds=None, only=None):
    """Pass 1 (정답 노출 전, item by item), then pass 2 (original prefixes that show the answer).

    `only` limits the run to some items; their rows are saved and served again by a later complete run.
    """
    memo, rows = {}, []
    by_item = defaultdict(list)
    for c in cells:
        by_item[c['item']['id']].append(c)
    require(only is None or all(i in by_item for i in only), 'unknown item')
    chosen = [i for i in by_item if only is None or i in only]
    for number in (1, 2):
        for item_id in chosen:
            state(fresh.root, 'running', pass_=number, item=item_id, rows=len(rows), load_seconds=seconds,
                  candidate=fresh.candidate, only=only)
            for c in by_item[item_id]:
                if number == 1:
                    row = dict(first_pass_row(fresh, c, memo), store='review-1211')
                    rows.append(rs.label(row, c, 'screened'))
                    if c['action'] != 'cut':
                        rows.append(rs.label(row, c, 'original'))
                elif c['action'] == 'cut':
                    row = dict(fresh.receive_cell(PHASE, c, c['point'], None, memo), store='review-1211')
                    rows.append(rs.label(row, c, 'original'))
            write_report(folder, rows, False, fresh.candidate)
    n = sum(len(by_item[i]) for i in chosen)
    require(sum(r['condition'] == 'screened' for r in rows) == n == rc.PER_ITEM*len(chosen)
            and sum(r['condition'] == 'original' for r in rows) == n, 'incomplete cohort')
    write_report(folder, rows, only is None, fresh.candidate)
    return rows


def plan(candidate, signature_of_saved, previous_fingerprint, pairs):
    spec = spec_of(candidate)
    p = dict(phase=SCREENED, base_phase=PHASE, arm='review_'+candidate, candidate=candidate,
             cue=spec['cue'], note=spec['note'], external=spec.get('external'), datasets=list(rc.DATASETS), seed=17,
             receiver_thinking='on, budget full (what is left of the context), same seed and sampling as fixed_receiver_on',
             condition='정답 노출 전: keep cells use the original prefix, cut cells the earlier screened prefix',
             order='pass 1: all cells in the screened condition, item by item; pass 2: original prefixes of cut cells',
             reuse='requests with an identical prompt share one measured request',
             chosen_by='review-1209/calibrate_review.py (probe and outcome stages on prefixes whose state is known)',
             saved_protocol=signature_of_saved, first_review_protocol=previous_fingerprint,
             screening=study.digest(sorted((p_['file'], p_['action'], p_.get('cut_sha'), p_.get('receiver_record'))
                                           for p_ in pairs.values())),
             files={n: study.sha(HERE.parent/n) for n in FILES})
    p = json.loads(json.dumps(p))
    return p, study.digest(p)


def check(candidate):
    _, _, original, previous_fp, pairs, cells = rs.prepare()
    _, signature = plan(candidate, original, previous_fp, pairs)
    texts = {(other(c['provider']), rs.sha_text(cal.prefix_of(c))) for c in cells if cal.prefix_of(c)}
    print(json.dumps(dict(candidate=candidate, cells=len(cells), actions=Counter(c['action'] for c in cells),
                          unique_first_pass_prefixes=len(texts), store=str(store_of(candidate)),
                          fingerprint=signature), ensure_ascii=False))


def run(candidate, only=None):
    store = store_of(candidate)
    spec_of(candidate)
    store.mkdir(parents=True, exist_ok=True)
    with (store/'worker.lock').open('a') as single:
        fcntl.flock(single, fcntl.LOCK_EX | fcntl.LOCK_NB)
        data, cfg, original, previous_fp, pairs, cells = rs.prepare()
        p, signature = plan(candidate, original, previous_fp, pairs)
        manifest = store/'protocol.json'
        if manifest.exists():
            require(study.read_json(manifest) == dict(plan=p, fingerprint=signature),
                    'protocol of this candidate changed; use a new folder')
        else:
            study.atomic_json(manifest, dict(plan=p, fingerprint=signature))
        folder = store/'stages'/SCREENED
        folder.mkdir(parents=True, exist_ok=True)
        with (base.BASE/'.controlled-pilot.lock').open('a') as gpu:
            state(store, 'waiting_for_gpu_lock', candidate=candidate)
            fcntl.flock(gpu, fcntl.LOCK_EX)
            state(store, 'loading_models', candidate=candidate)
            models, seconds = rc.load_models(cfg)
            try:
                fresh = RerunStudy(store, base.ARCHIVE, data, cfg, signature, (), models, load_seconds=seconds,
                                   candidate=candidate)
                rows = run_cells(fresh, cells, folder, seconds, only)
                state(store, 'completed' if only is None else 'items_done', rows=len(rows), candidate=candidate,
                      only=only)
            except BaseException as error:
                state(store, 'failed', error=repr(error), detail=traceback.format_exc(), candidate=candidate)
                raise
            finally:
                for m in models.values():
                    m.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['check', 'run'])
    parser.add_argument('candidate')
    parser.add_argument('--items', nargs='+', type=int, default=None,
                        help='AIME item numbers to run first (their rows are reused by the complete run)')
    args = parser.parse_args()
    if args.action == 'check':
        check(args.candidate)
    else:
        run(args.candidate, ['aime2025/test/%d' % n for n in args.items] if args.items else None)
