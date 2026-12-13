"""Judge first, then branch (12/13). Diagnostic: it measures the receiver's judgement only.

Why this exists. Two review prompts were written into the receiver's thinking (review_v3 on 12/9 and
`first_restart` on 12/12). Read on the first 15 items of the `first_restart` run:

* The review is not a judgement. Asked to check the reasoning it received, the receiver solves the problem
  again in its own words from the problem statement, also when the received reasoning is right. On AIME Q8
  the plain continuation was right at three cuts with 8,801 to 14,219 receiver tokens; with either review
  prompt the receiver wrote 23,013 to 37,612 tokens and was wrong in 5 of the 6 requests.
* Unfinished reasoning is not right or wrong. A cut often falls where the provider itself is in doubt
  (Q26, 8B->4B at 50%: the prefix ends after "Wait, perhaps there is a misunderstanding here."). The
  receiver read that as a mistake, started again and was wrong after 34,576 tokens; the plain continuation
  was right after 8,455.
* A wrong prefix stays in the context. On Q17 the 8B is right alone in 3 of 4 seeds and right in 1 of the
  7 plain continuations of the 4B's reasoning.
* On the 126 requests of those items that hand over unfinished reasoning, the plain continuation was right
  in 46, review_v3 in 40 and `first_restart` in 42.

What the saved rows say about the ceiling (30 items, 210 cells per direction). For 4B->8B the plain
continuation is right in 148 cells and the 8B alone in 161; choosing the better branch in every cell gives
164. For 8B->4B: 151, 147 (4B alone) and 156. So the judgement is worth at most 16 cells for 4B->8B, nearly
all of them Q10 and Q17, and a wrong judgement must not cost an answer.

The design measured here. The receiver is asked for one decision and nothing else:

  KEEP     the reasoning is taken over. What follows is the plain continuation of that prefix, with no
           review text in it. That request is already measured (fixed_receiver_on, and its 정답 노출 전
           replay for a cut cell).
  DISCARD  the reasoning is dropped from the receiver's input, and the receiver solves the problem from the
           problem statement alone. That request is measured too (the receiver's solo run, seed 17).

So only the decision is generated here, with a small cap, once per unique (receiver, prefix). `score` then
reads what each cell gets from its decision: the answer, the receiver's tokens and the time up to the answer
(provider time to the cut + the decision + the chosen branch). A decision that cannot be read counts as KEEP.
A wrong DISCARD costs tokens, not the answer, whenever the receiver solves the item alone.

Gates. `word` and `check` write the question into the receiver's thinking after the received reasoning, as
the review prompts did; `check` allows a few sentences before the decision. `word_external` shows the
reasoning in the question turn as another model's attempt, so that it is not the receiver's own thought.
The wording differs by provider as the 12/9 feedback asks: reasoning of the smaller model may contain a
mistake, reasoning of the larger model is most likely right.

Limits. The solo result is one sample (seed 17): the 8B alone solved Q10 in 1 of 4 seeds and Q17 in 3 of 4.
The gates are judged on the AIME cells they will be reported on, so the choice between gates is in-sample.
"""
import argparse
import fcntl
import json
import os
import re
import sys
import traceback
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/'review-1209'))
import calibrate_review as cal
import review_continue as rc
import review_screened as rs

base, study = rc.base, rc.study
require, other = rc.require, rc.other
SMALL, LARGE = rc.SMALL, rc.LARGE
STORE = HERE/'gate'

WHY = {SMALL: '; it may contain a mistake', LARGE: '; it is most likely right'}
# An unfinished thought is what a cut leaves behind, and the provider's own doubts are part of its reasoning.
RULE = (" I will not go on solving the problem in this step. A thought that is unfinished, or a doubt that the "
        "reasoning raises itself, is not a reason to discard it; a wrong reading of the problem or a wrong "
        "setup is.")
_INSIDE = ("\n\nBefore continuing, I will decide one thing only: whether to keep the reasoning so far and continue "
           "from it, or to discard it and solve the problem again from the problem statement{why}." + RULE)
_WORD = " My decision is one word, KEEP or DISCARD, followed by one sentence that names the reason. Decision:"
_CHECK = (" I first compare the setup of the reasoning with the problem statement in a few sentences, and then I "
          "write the line 'Decision: KEEP' or 'Decision: DISCARD'. Comparing the setup with the problem "
          "statement, first,")
_OUTSIDE = ("Before solving, I will decide one thing only: whether to keep the given reasoning and continue from "
            "it, or to discard it and solve the problem from the problem statement myself{why}." + RULE + _WORD)
_ATTEMPT = "\n\n--- reasoning so far ---\n{attempt}\n--- end of the reasoning so far ---"
SHOWN = {
    SMALL: ("Another, smaller model (Qwen3-4B) worked on this problem. Its reasoning so far is given below; it may "
            "contain a mistake, and it may stop partway." + _ATTEMPT),
    LARGE: ("Another, larger model (Qwen3-8B) worked on this problem. Its reasoning so far is given below; it is "
            "most likely right, and it may stop partway." + _ATTEMPT),
}


def _each(template, tail=''):
    return {k: template.format(why=v) + tail for k, v in WHY.items()}


GATES = {
    'word': dict(cue=_each(_INSIDE, _WORD), budget=150),
    'check': dict(cue=_each(_INSIDE, _CHECK), budget=800),
    'word_external': dict(cue=_each(_OUTSIDE), budget=150, external=SHOWN),
}
COUNTS = ('cells', 'judged', 'not_judged_yet', 'gate', 'plain_continuation', 'receiver_alone', 'better_branch',
          'only_keep_is_right', 'only_keep_is_right_and_taken', 'only_discard_is_right',
          'only_discard_is_right_and_taken')
_LINE = re.compile(r'Decision:\W*(KEEP|DISCARD)\b')
_FIRST = re.compile(r'\b(KEEP|DISCARD)\b')


def decision(gate, text):
    """KEEP, DISCARD or None, read from what the receiver added after the cue."""
    after_colon = GATES[gate]['cue'][SMALL].endswith('Decision:')
    found = (_FIRST if after_colon else _LINE).search(text or '')
    return found.group(1) if found else None


def requests(cells):
    """Every unique first-pass (receiver, 정답 노출 전 prefix), in cell order, with the cells that share it."""
    out = {}
    for c in cells:
        text = cal.prefix_of(c)
        if not text:
            continue
        key = (other(c['provider']), rs.sha_text(text))
        if key not in out:
            n = c['screened_point']['n'] if c['action'] == 'cut' else c['point']['n']
            out[key] = dict(key=key, cell=c, text=text, prefix_tokens=n, cells=[])
        require(out[key]['cell']['item']['id'] == c['item']['id'], 'one prefix belongs to two items')
        out[key]['cells'].append(c['method']+':'+str(c['level']))
    return list(out.values())


def ask(models, cfg, req, gate):
    """One decision request; the request is checked before the row is built."""
    spec, cell = GATES[gate], req['cell']
    provider, receiver = cell['provider'], other(cell['provider'])
    cue, shown = spec['cue'][provider], spec.get('external')
    note = shown[provider].format(attempt=req['text']) if shown else ''
    prefix = cue if shown else req['text'] + cue
    item = cal.with_note(cell['item'], note)
    res = cal.solve(models[receiver], item, cfg[item['dataset']], spec['budget'], prefix)
    shared = dict(gate=gate, item=cell['item']['id'], provider=provider, receiver=receiver, cells=req['cells'],
                  prefix_tokens=req['prefix_tokens'], prefix_sha=req['key'][1], budget=spec['budget'], seed=17,
                  status=res['status'], seconds=res['seconds'], prefix_tail=req['text'][-300:])
    if not res['stages']:  # the prefix plus this cap does not fit the receiver's context
        return dict(shared, cause=res.get('cause'), decision=None, text='', trace_tokens=0, termination='not_sent',
                    room=None, input_tokens=None, prompt_sha=None)
    st = res['stages'][0]
    require(st['model'] == receiver and st['prompt'].endswith('<think>\n'+prefix+'\n')
            and st['prompt'].count('<think>\n') == 1, 'decision request lost the prefix or the open thinking')
    head, thought = st['prompt'].split('<think>\n')
    require(((note in head) and req['text'] not in thought) if shown else
            ('--- reasoning so far ---' not in head and thought == req['text'] + cue + '\n'),
            'the received reasoning is not where this gate puts it')
    tr = res.get('additional_trace') or {}
    text = tr.get('text') or ''
    return dict(shared, decision=decision(gate, text), text=text, trace_tokens=len(tr.get('ids') or []),
                termination=tr.get('termination'), room=tr.get('effective_budget'),
                input_tokens=st.get('input_tokens'), prompt_sha=rs.sha_text(st['prompt']))


def result_file(gate):
    return STORE/('gate-'+gate+'.json')


def read_rows(gate):
    path = result_file(gate)
    return study.read_json(path)['rows'] if path.exists() else []


def branches(cell, solo):
    """What each branch gives this cell, from saved rows: answer, receiver tokens, receiver seconds.

    `solo` is the cell's fixed_receiver_on row. Its `seconds` and `output` include the provider's part up to
    the cut; a cut cell takes the receiver's part from its 정답 노출 전 replay.
    """
    cut = cell['action'] == 'cut'
    point = cell['screened_point'] if cut else cell['point']
    donor = point['cost']['seconds']
    if cut:
        ref = cell['screened_ref']
        keep_seconds, keep_tokens = ref['previous_receiver_seconds'], ref['previous_receiver_output']
    else:
        keep_seconds, keep_tokens = float(solo['seconds']) - donor, int(solo['output']) - point['n']
    require(keep_seconds > 0 and keep_tokens >= 0, 'saved receiver cost of the plain continuation is not usable')
    return dict(donor_seconds=donor,
                keep=dict(correct=bool(cell['previous_screened_correct']), seconds=keep_seconds, tokens=keep_tokens),
                discard=dict(correct=solo['solo_full_correct'] == 'True', seconds=float(solo['solo_full_seconds']),
                             tokens=int(solo['solo_full_tokens'])))


def score(cells, baseline, rows, gate):
    """Per direction: what the cells get when each one follows the decision made for its prefix.

    A cell without a delivered prefix stays as the plain run counted it (not delivered, wrong). A missing or
    unreadable decision is KEEP.
    """
    by_prefix = {(r['receiver'], r['prefix_sha']): r for r in rows}
    out = {}
    for provider in (SMALL, LARGE):
        t = Counter(dict.fromkeys(COUNTS, 0))
        seconds = Counter()
        tokens = Counter()
        for c in cells:
            if c['provider'] != provider:
                continue
            t['cells'] += 1
            text = cal.prefix_of(c)
            if not text:
                continue
            row = by_prefix.get((other(provider), rs.sha_text(text)))
            if row is None:
                t['not_judged_yet'] += 1
                continue
            b = branches(c, baseline[(c['item']['id'], provider, c['method'], int(c['level']))])
            said = row['decision']
            took = 'discard' if said == 'DISCARD' else 'keep'
            t['judged'] += 1
            t['decided_'+str(said)] += 1
            t['gate'] += b[took]['correct']
            t['plain_continuation'] += b['keep']['correct']
            t['receiver_alone'] += b['discard']['correct']
            t['better_branch'] += b['keep']['correct'] or b['discard']['correct']
            if b['keep']['correct'] != b['discard']['correct']:
                need = 'keep' if b['keep']['correct'] else 'discard'
                t['only_'+need+'_is_right'] += 1
                t['only_'+need+'_is_right_and_taken'] += took == need
            seconds['gate'] += b['donor_seconds'] + row['seconds'] + b[took]['seconds']
            seconds['plain_continuation'] += b['donor_seconds'] + b['keep']['seconds']
            seconds['receiver_alone'] += b['discard']['seconds']
            tokens['gate'] += row['trace_tokens'] + b[took]['tokens']
            tokens['plain_continuation'] += b['keep']['tokens']
            tokens['receiver_alone'] += b['discard']['tokens']
        n = t['judged']
        out[provider+'->'+other(provider)] = dict(
            t, mean_seconds_to_answer={k: v/n for k, v in seconds.items()} if n else {},
            mean_receiver_tokens={k: v/n for k, v in tokens.items()} if n else {})
    return out


def state(label, **fields):
    study.atomic_json(STORE/'status.json', dict(state=label, pid=os.getpid(), at=study.now(), **fields))


def run(gates, items=None):
    """Ask every unique first-pass prefix for a decision; saved rows are not asked again."""
    require(bool(gates) and all(g in GATES for g in gates), 'unknown gate')
    STORE.mkdir(parents=True, exist_ok=True)
    with (STORE/'worker.lock').open('a') as single:
        fcntl.flock(single, fcntl.LOCK_EX | fcntl.LOCK_NB)
        _, cfg, _, _, _, cells = rs.prepare()
        todo = [r for r in requests(cells) if items is None or r['cell']['item']['id'] in items]
        require(bool(todo), 'no request is left for these items')
        with (base.BASE/'.controlled-pilot.lock').open('a') as gpu:
            state('waiting_for_gpu_lock', gates=gates)
            fcntl.flock(gpu, fcntl.LOCK_EX)
            state('loading_models', gates=gates)
            models, seconds = rc.load_models(cfg)
            try:
                for gate in gates:
                    rows = read_rows(gate)
                    done = {(r['receiver'], r['prefix_sha']) for r in rows}
                    for req in todo:
                        if req['key'] in done:
                            continue
                        state('running', gate=gate, gates=gates, rows=len(rows), of=len(todo),
                              item=req['cell']['item']['id'])
                        rows.append(ask(models, cfg, req, gate))
                        study.atomic_json(result_file(gate), dict(
                            gate=gate, cue=GATES[gate]['cue'], external=GATES[gate].get('external'),
                            budget=GATES[gate]['budget'], seed=17, load_seconds=seconds, at=study.now(), rows=rows,
                            decisions=Counter(str(r['decision']) for r in rows)))
                state('completed', gates=gates)
            except BaseException as error:
                state('failed', error=repr(error), detail=traceback.format_exc())
                raise
            finally:
                for m in models.values():
                    m.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['list', 'run', 'score'])
    parser.add_argument('gates', nargs='*')
    parser.add_argument('--items', nargs='+', type=int, default=None, help='only these AIME item numbers')
    args = parser.parse_args()
    if args.action == 'run':
        run(args.gates, ['aime2025/test/%d' % n for n in args.items] if args.items else None)
    else:
        _, _, _, _, _, planned = rs.prepare()
        if args.action == 'list':
            reqs = requests(planned)
            print(json.dumps(dict(cells=len(planned), unique_requests=len(reqs),
                                  by_receiver=Counter(r['key'][0] for r in reqs), gates=sorted(GATES)),
                             ensure_ascii=False))
        else:
            print(json.dumps({g: score(planned, rs.baseline_rows(), read_rows(g), g) for g in args.gates or GATES},
                             ensure_ascii=False, indent=1))
