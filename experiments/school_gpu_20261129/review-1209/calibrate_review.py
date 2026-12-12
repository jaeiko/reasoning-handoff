"""Calibration of the receiver's review prompt against what the 12/9 feedback asks for.

Diagnostic only: these rows are never pooled with a reported run.

Why this exists. The first review run (arm review_v3) picked its cue by one test: does the receiver
keep thinking for 200 tokens. That is not the behaviour the feedback asks for. The feedback (and the
user's wording of the cue) asks for a triage:

* the provider's reasoning is right  -> take it over as it is and continue from where it stopped;
* the provider's reasoning is wrong  -> find where it went wrong, redo from there, then answer.

What the audit of review_v3 showed (12/11, 244 unique requests):

* On the 15 finished provider solutions that end on a wrong answer, the receiver repaired none and
  gave the same wrong answer as the plain continuation in 14. On AIME Q9 "57", the case the professor named, the
  8B called the 4B's work "my previous reasoning", tried again for 1,808 tokens, found a different
  count, and then went back to 57 "given the time I've spent".
* Two ways the review failed, read on the two finished 4B solutions that the 8B solves alone (Q10 and
  Q17; on the other 13 finished wrong solutions the receiver alone is wrong too). Q10: the 8B wrote
  that "it is likely that there is an error in the calculation" and then "given the time invested and
  the need to provide an answer" kept the 4B's 50 after 437 tokens. Q17: it re-read the 4B's totals,
  wrote "this seems correct" without recomputing them, and kept 74 after 842 tokens.
* The receiver's context is 40,960 tokens in total (max_position_embeddings), so after a 27k-token
  prefix it has about 13k tokens left. A repair has to start from the provider's work; the 8B's own
  solutions of Q10 and Q17 took 23,374 and 14,172 tokens.
* The cue hardly changed how much the receiver writes (median 9,492 vs 9,028 tokens for 4B->8B and
  8,365 vs 8,455 for 8B->4B on prefixes without the answer).
* Every cell is one sample and the plain continuation was never sampled twice, so it is unknown how
  many of the 6 gains and 19 losses are chance.

So a candidate prompt is measured here on prefixes whose state is known, before any full run:

  right_track     정답 노출 전 cuts. The provider's reasoning stops right before the answer first
                  appears, and the plain continuation got every one of them right. A working prompt
                  keeps them right.
  repairable      unfinished reasoning of a provider that is wrong alone, handed to a receiver that
                  is right alone (4B->8B on Q10 and Q17, before the end of the 4B's reasoning). The
                  receiver has room left here, yet the plain continuation was right on 1 of these 10
                  prefixes and review_v3 on 2. This is the case the feedback describes: the smaller
                  model went wrong and the larger one is able to do it right. A working prompt
                  brings the receiver back to what it does alone.
  finished_wrong  complete provider reasoning (offline 100%) that never reaches the answer. Little
                  room is left here (5,851 tokens on Q10, 8,039 on Q17), and on the other 13 the
                  receiver is wrong alone too, so few repairs are possible (Q9 "57" is one of the 13).
  midway          unfinished reasoning (offline 50%, no answer yet). The receiver has to go on
                  reasoning here, not answer at once.

Stages: `probe` gives each request 300 thinking tokens, to read how the receiver starts. `outcome`
runs right_track, repairable and finished_wrong to an answer with the budget of a reported run
('full': what is left of the receiver's context), so an outcome row is the row a full run would
produce for that prefix. `list` and `summary` need no model.

What the first probe showed (12/11, 14 prefixes per candidate). The pinned template puts a newline after
the prefix, so a cue is always followed by a line break. After the user's wording ending in a full stop the
receiver closed its thinking with 0 added tokens on 9 of 14 prefixes and answered wrong on 8 of the 9, among
them unfinished reasoning (Q10 at 8,192 tokens) and a 정답 노출 전 cut. With ` So far, the reasoning` as the
last words it did so on 6 to 8 of 14. So an in-thought cue must end in words that the receiver has to go on
from. The tail of review_v3 did that (1 of 14 closed) but pointed the check at the problem, and the receiver
then re-derived the solution from the start: it lost 10 of the 98 정답 노출 전 cells for 4B->8B and 2 of 98
for 8B->4B that the plain continuation had right. With `external` the receiver began to solve the problem from
its first step on most prefixes. The second-round candidates keep the user's wording and end by pointing the
first words of the check at the received reasoning.

References measured with the candidates: `plain` is the plain continuation with the original seed (it
must reproduce the saved answers), and `plain_s18` is the plain continuation with another seed. The
second one gives the number of answers that change by chance alone.

Stage `alone` (12/12) runs one model alone on an item with other seeds. The groups above rest on what each
model did alone in one sample (seed 17): "repairable" means the 4B was wrong alone and the 8B right alone, and
that holds for two items only (Q10 and Q17). When the plain continuation, review_v3 and `external` all stay at 1
or 2 right of those 10 prefixes, the question is how often the 8B solves the two items alone at all. Seed 17 is
run again first; it must reproduce the saved solo result.

What `first` and stage `alone` showed (12/12). On the 10 repairable prefixes `first` was right on 1 (plain 1,
plain_s18 2, review_v3 2, external 1) and on the 15 finished wrong solutions on none. The 8B alone solved Q10
with seed 17 only (seeds 18 and 19 wrong), so Q10 is not an item the 8B solves; it solved Q17 with seeds 17
and 18 (the other runs were not finished when this was written). On Q17 the receiver did what the cue asks
for up to a point: on two of the five prefixes it named the 4B's mistake ("the number of internal sides in a
2x2 grid of squares should be 4. But according to my previous count, I had five. Where is the mistake?"), then
went on inside the 4B's labelling and case split and ended on a guess ("Given that I'm stuck, I'll conclude
that the answer is 60"). `first_restart` adds one sentence for that case: after a mistake is found, go back to
the problem statement instead of patching. It is measured on the Q17 prefixes first
(`outcome first_restart --groups repairable --items 17`).

Selection rule, fixed before any outcome row is read. A candidate passes only if it loses no more
right_track answers than `plain_s18` does. Among the passing candidates, the one with more right
answers on repairable and finished_wrong prefixes together wins; on a tie, the one that adds fewer
tokens. If no candidate has more of them right than `plain_s18`, that is the result, and no full run
starts without the user. The choice uses AIME prefixes, so the AIME numbers of the chosen prompt are
in-sample for that choice; MMLU-Pro is the out-of-sample check.

12/12: no candidate had more of them right than `plain_s18`, and the user decided to run the full AIME rerun
with the new prompt. select_review.py applies the right_track part of the rule to the prompt that goes into
that run (`guard`) and decides between `first` and `first_restart` (`choose`).
"""
import argparse
import fcntl
import json
import os
import sys
import traceback
from collections import defaultdict
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import review_continue as rc
import review_screened as rs

base, study = rc.base, rc.study
require, other = rc.require, rc.other
SMALL, LARGE = rc.SMALL, rc.LARGE
STORE = HERE/'calibration-1211'
GROUPS = ('right_track', 'repairable', 'finished_wrong', 'midway')
BUDGETS = dict(probe={g: 300 for g in GROUPS},
               outcome=dict(right_track='full', repairable='full', finished_wrong='full'))
# Cases read by hand in review_v3; they are always part of a sample. Q10 and Q17 are the two finished 4B
# solutions that the 8B solves alone, so they are the ones a working review can repair.
PINNED = {(SMALL, 'aime2025/test/9'), (SMALL, 'aime2025/test/10'), (SMALL, 'aime2025/test/17'),
          (SMALL, 'aime2025/test/20'), (SMALL, 'aime2025/test/1'), (LARGE, 'aime2025/test/19')}

# The user's wording (12/9), without the two additions review_v3 made ("checking each step carefully"
# and the tail "Checking it against the problem, first,"). The provider-specific part follows the
# feedback: reasoning from the larger model is most likely right, so the smaller receiver checks briefly.
_BODY = ("\n\nBefore continuing, let me first {how}check whether the reasoning so far has been heading in the "
         "right direction for this problem{why}. If it is right, I will take it over as it is and continue "
         "from where it stopped. If it is wrong, I will work out where it went wrong, redo the reasoning from "
         "there, and then give the answer.")
BODY = {SMALL: _BODY.format(how='', why=', because it may contain a mistake'),
        LARGE: _BODY.format(how='briefly ', why='; it is most likely right')}
# What the review of review_v3 did not do on Q9 and Q10: it noticed an error and kept the earlier result.
STRICT_I = (" If I notice a mistake or an inconsistency, I will not keep the earlier result just because it is "
            "already written; I will redo that part before answering.")
STRICT_YOU = (" If you notice a mistake or an inconsistency, do not keep the earlier result just because it is "
              "already written; redo that part before answering.")
# The same instruction in the receiver's question turn, with who wrote the reasoning. The thinking then
# holds the provider's reasoning only, so the receiver's first token continues from where the provider stopped.
_TRIAGE = ("If it is right, take it over as it is and continue from exactly where it stops. If it is wrong, work "
           "out where it went wrong, redo the reasoning from there, and then give the answer.")
NOTE = {
    SMALL: ("Note: the reasoning already in your thinking was written by a smaller model (Qwen3-4B), so it may "
            "contain a mistake, and it may stop partway. First check whether it has been heading in the right "
            "direction for this problem. " + _TRIAGE),
    LARGE: ("Note: the reasoning already in your thinking was written by a larger model (Qwen3-8B), so it is most "
            "likely right, and it may stop partway. Check its direction only briefly. " + _TRIAGE),
}
# The provider's reasoning shown in the question turn as another model's attempt; the receiver's thinking
# starts empty. This is a different way to hand the reasoning over (it is no longer the receiver's own
# thought), measured here because the receiver of review_v3 treated the received reasoning as its own.
_ATTEMPT = "\n\n--- reasoning so far ---\n{attempt}\n--- end of the reasoning so far ---"
EXTERNAL = {
    SMALL: ("Another, smaller model (Qwen3-4B) worked on this problem. Its reasoning so far is given below; it may "
            "contain a mistake, and it may stop partway. First check whether it has been heading in the right "
            "direction for this problem. " + _TRIAGE + _ATTEMPT),
    LARGE: ("Another, larger model (Qwen3-8B) worked on this problem. Its reasoning so far is given below; it is "
            "most likely right, and it may stop partway. Check its direction only briefly. " + _TRIAGE + _ATTEMPT),
}
NONE = {SMALL: '', LARGE: ''}
START = '\n\nBefore continuing, let me check the reasoning so far.'
SOFAR = ' So far, the reasoning'  # opens a judgement of the received reasoning, not a re-reading of the problem

# Second round (12/12): endings that the receiver has to go on from, pointed at the received reasoning.
FIRST = ' Checking the reasoning so far, first,'
COLON = '\n\nCheck of the reasoning so far:'
# What the review of review_v3 did not do on Q17: it re-read the earlier totals and called them correct.
RECOMPUTE = ' To check it, I will recompute the key intermediate results myself rather than only re-read them.'
OPEN = '\n\nBefore continuing, let me check the reasoning so far. Checking it, first,'
# What the review of `first` did not do on Q17: it named the mistake and kept working inside the earlier setup.
RESTART = (" If I find a mistake, I will not patch the earlier reasoning or keep its notation and case split; "
           "I will go back to the problem statement and solve the problem again in my own way before answering.")
# With `external` the thinking starts empty; these are its first words, so the receiver checks the given
# reasoning and goes on from it rather than solving the problem again from its first step.
OPEN_EXTERNAL = ('Rather than starting over, let me check the given reasoning and continue from where it stops. '
                 'Checking the given reasoning, first,')


def _each(tail, source=BODY):
    return {k: v + tail for k, v in source.items()}


CANDIDATES = {
    # References under the same harness: the plain continuation and the cue of the first review run.
    'plain': dict(cue=NONE, note=NONE),
    'plain_s18': dict(cue=NONE, note=NONE, seed=18),
    'v3': dict(cue=dict(rc.CUES), note=NONE),
    # In-thought cue. `user` is the user's wording and nothing else.
    'user': dict(cue=BODY, note=NONE),
    'sofar': dict(cue=_each(SOFAR), note=NONE),
    'sofar_strict': dict(cue=_each(STRICT_I + SOFAR), note=NONE),
    # Instruction in the question turn; nothing is added to the thinking.
    'note': dict(cue=NONE, note=NOTE),
    # Instruction in the question turn plus a short in-thought start of the check.
    'note_sofar': dict(cue={k: START + SOFAR for k in (SMALL, LARGE)}, note=NOTE),
    'note_sofar_strict': dict(cue={k: START + SOFAR for k in (SMALL, LARGE)}, note=_each(STRICT_YOU, NOTE)),
    # The provider's reasoning as another model's attempt in the question turn; empty thinking.
    'external': dict(cue=NONE, note=NONE, external=EXTERNAL),
    # Second round: the user's wording with an ending the receiver has to go on from.
    'first': dict(cue=_each(FIRST), note=NONE),
    'first_strict': dict(cue=_each(STRICT_I + FIRST), note=NONE),
    'first_recompute': dict(cue=_each(RECOMPUTE + FIRST), note=NONE),
    'colon': dict(cue=_each(COLON), note=NONE),
    # Third round: after a mistake is found, start again from the problem statement.
    'first_restart': dict(cue=_each(RESTART + FIRST), note=NONE),
    'note_first': dict(cue={k: OPEN for k in (SMALL, LARGE)}, note=NOTE),
    # Another model's attempt in the question turn; the receiver's own thinking opens with the check.
    'external_first': dict(cue={k: OPEN_EXTERNAL for k in (SMALL, LARGE)}, note=NONE, external=EXTERNAL),
}


def solve(model, item, cfg, budget, prefix, seed=17):
    """study.solve; another seed goes through the same pinned solver with only the seed changed."""
    if seed == 17:
        return study.solve(model, item, cfg, budget, prefix)
    pinned = study.ctl.solve

    def seeded(journal, model_, item_, _seed, config, budget_, prefix_=''):
        return pinned(journal, model_, item_, seed, config, budget_, prefix_)
    study.ctl.solve = seeded
    try:
        return study.solve(model, item, cfg, budget, prefix)
    finally:
        study.ctl.solve = pinned


def with_note(item, note):
    """The item with the note placed after the task text, before the pinned answer-format instruction."""
    return dict(item, question=item['question'] + '\n\n' + note) if note else item


def prefix_of(cell):
    """The 정답 노출 전 prefix of a cell; None when the provider had no usable prefix."""
    if cell['action'] == 'cut':
        return cell['screened_point']['text']
    return cell['point'].get('text')


def labels_of(cell, solo=None):
    """(state of the prefix, repairable) for one cell.

    `solo` is the cell's fixed_receiver_on row; it carries what each model does alone with full reasoning.
    """
    label = None
    if cell['action'] == 'cut':
        label = 'right_track'
    elif cell['action'] == 'keep' and cell['method'] == 'offline':
        label = {100: 'finished_wrong', 50: 'midway'}.get(int(cell['level']))
    repairable = bool(cell['action'] == 'keep' and solo and solo.get('provider_solo_full_correct') == 'False'
                      and solo.get('solo_full_correct') == 'True')
    return label, repairable


def requests(cells, baseline=None):
    """Unique (receiver, prefix) requests per group, in cell order, with the cells that share each one.

    A prefix that is the provider's complete reasoning stays in finished_wrong even when the receiver is
    right alone, because hardly any room is left after it; any other prefix of such a pair is repairable.
    """
    out = {}
    for c in cells:
        solo = (baseline or {}).get((c['item']['id'], c['provider'], c['method'], int(c['level'])))
        (label, repairable), text = labels_of(c, solo), prefix_of(c)
        if (label is None and not repairable) or not text:
            continue
        key = (other(c['provider']), rs.sha_text(text))
        if key not in out:
            n = c['screened_point']['n'] if c['action'] == 'cut' else c['point']['n']
            out[key] = dict(labels=set(), repairable=False, cell=c, text=text, prefix_tokens=n, cells=[], key=key,
                            old_correct=bool(c['previous_screened_correct']),
                            receiver_alone=None if solo is None else solo.get('solo_full_correct') == 'True',
                            provider_alone=None if solo is None else solo.get('provider_solo_full_correct') == 'True')
        r = out[key]
        require(r['cell']['item']['id'] == c['item']['id'], 'one prefix belongs to two items')
        r['labels'] |= {label} - {None}
        r['repairable'] |= repairable
        r['cells'].append(c['method']+':'+str(c['level']))
    for r in out.values():
        labels, repairable = r.pop('labels'), r.pop('repairable')
        require(len(labels) <= 1, 'one prefix belongs to two calibration groups')
        label = next(iter(labels), None)
        r['group'] = 'repairable' if repairable and label not in ('right_track', 'finished_wrong') else label
    return list(out.values())


def sample(reqs, per_group):
    """Up to per_group requests for each provider and group; the hand-read cases come first."""
    picked = []
    for provider in (SMALL, LARGE):
        for g in GROUPS:
            part = [r for r in reqs if r['group'] == g and r['cell']['provider'] == provider]
            part.sort(key=lambda r: (provider, r['cell']['item']['id']) not in PINNED)  # stable: pinned first
            picked += part if per_group is None else part[:per_group]
    return picked


def ask(models, cfg, req, name, budget):
    """One receiver request for a candidate; the request is checked before the row is built."""
    cand, cell = CANDIDATES[name], req['cell']
    provider, receiver = cell['provider'], other(cell['provider'])
    cue, note, seed = cand['cue'][provider], cand['note'][provider], cand.get('seed', 17)
    external = cand.get('external')
    if external:
        note, prefix = external[provider].format(attempt=req['text']), cue  # cue: first words of its own thinking
    else:
        prefix = req['text'] + cue
    item = with_note(cell['item'], note)
    res = solve(models[receiver], item, cfg[item['dataset']], budget, prefix, seed)
    shared = dict(candidate=name, group=req['group'], item=cell['item']['id'], provider=provider, receiver=receiver,
                  cells=req['cells'], prefix_tokens=req['prefix_tokens'], prefix_sha=req['key'][1], budget=budget,
                  seed=seed, status=res['status'], gold=cell['item']['answer'], old_correct=req['old_correct'],
                  receiver_alone=req.get('receiver_alone'), provider_alone=req.get('provider_alone'),
                  source_stop=cell['stop'], prefix_tail=req['text'][-300:], seconds=res['seconds'])
    if not res['stages']:  # the prefix plus this cap does not fit the receiver's context
        return dict(shared, cause=res.get('cause'), predicted=None, correct=False, trace_tokens=0,
                    termination='not_sent', room=None, input_tokens=None, starts_with='', ends_with='', text='',
                    prompt_sha=None)
    st = res['stages'][0]
    require(st['model'] == receiver and st['prompt'].endswith('<think>\n'+(prefix+'\n' if prefix else ''))
            and st['prompt'].count('<think>\n') == 1, 'calibration request lost the prefix or the open thinking')
    head = st['prompt'].split('<think>\n')[0]
    require((note in head) if note else ('Note: the reasoning already in your thinking' not in head
                                         and '--- reasoning so far ---' not in head),
            'question turn does not match the candidate')
    if cell['action'] == 'cut' and not note:
        ref = cell['screened_ref']
        require(st['prompt'] == ref['prompt'][:-1] + cue + '\n' and st['sampling'] == ref['sampling']
                and (st['seed'] == ref['seed']) == (seed == 17),
                'calibration request differs from the earlier screened request by more than the cue')
    tr = res.get('additional_trace') or {}
    text = tr.get('text') or ''
    return dict(shared, flags=res.get('flags'), observations=res.get('observations'),
                predicted=res['evaluation'].get('answer'),
                correct=bool(res['status'] == 'completed' and res['evaluation'].get('correct')),
                trace_tokens=len(tr.get('ids') or []), termination=tr.get('termination'),
                room=tr.get('effective_budget'), input_tokens=st.get('input_tokens'),
                starts_with=text[:700], ends_with=text[-400:], text=text, prompt_sha=rs.sha_text(st['prompt']))


def result_file(stage, name):
    return STORE/(stage+'-'+name+'.json')


def read_rows(stage, name):
    path = result_file(stage, name)
    return study.read_json(path)['rows'] if path.exists() else []


def summarize(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[(r['candidate'], r['group'], r['provider'])].append(r)
    out = []
    for (name, g, provider), vs in sorted(groups.items()):
        out.append(dict(candidate=name, group=g, provider=provider, n=len(vs),
                        correct=sum(r['correct'] for r in vs), plain_continuation_correct=sum(r['old_correct'] for r in vs),
                        receiver_alone_correct=sum(r.get('receiver_alone') is True for r in vs),
                        gained=sum(r['correct'] and not r['old_correct'] for r in vs),
                        lost=sum(r['old_correct'] and not r['correct'] for r in vs),
                        median_added_tokens=median(r['trace_tokens'] for r in vs),
                        max_added_tokens=max(r['trace_tokens'] for r in vs),
                        hit_cap=sum(r['termination'] == 'budget' for r in vs),
                        no_added_thought=sum(r['trace_tokens'] == 0 for r in vs)))
    return out


def state(label, **fields):
    study.atomic_json(STORE/'status.json', dict(state=label, pid=os.getpid(), at=study.now(), **fields))


def run(stage, names, per_group, groups=None, items=None):
    """Measure the candidates on the sampled requests; `groups` and `items` limit the requests, saved rows stay."""
    require(stage in BUDGETS and names and all(n in CANDIDATES for n in names), 'unknown stage or candidate')
    require(all(g in BUDGETS[stage] for g in groups or ()), 'this stage does not run that group')
    STORE.mkdir(exist_ok=True)
    with (STORE/'worker.lock').open('a') as single:
        fcntl.flock(single, fcntl.LOCK_EX | fcntl.LOCK_NB)
        _, cfg, _, _, _, cells = rs.prepare()
        todo = [r for r in sample(requests(cells, rs.baseline_rows()), per_group)
                if r['group'] in (groups or BUDGETS[stage]) and (items is None or r['cell']['item']['id'] in items)]
        require(bool(todo), 'no request is left for these groups and items')
        with (base.BASE/'.controlled-pilot.lock').open('a') as gpu:
            state('waiting_for_gpu_lock', stage=stage, candidates=names)
            fcntl.flock(gpu, fcntl.LOCK_EX)
            state('loading_models', stage=stage, candidates=names)
            models, seconds = rc.load_models(cfg)
            try:
                for name in names:
                    rows = read_rows(stage, name)
                    done = {(r['receiver'], r['prefix_sha']) for r in rows}
                    for req in todo:
                        if req['key'] in done:
                            continue
                        state('running', stage=stage, candidate=name, candidates=names, rows=len(rows),
                              of=len(todo), item=req['cell']['item']['id'], group=req['group'])
                        rows.append(ask(models, cfg, req, name, BUDGETS[stage][req['group']]))
                        study.atomic_json(result_file(stage, name), dict(
                            stage=stage, candidate=name, cue=CANDIDATES[name]['cue'], note=CANDIDATES[name]['note'],
                            external=CANDIDATES[name].get('external'), seed=CANDIDATES[name].get('seed', 17),
                            budgets=BUDGETS[stage], load_seconds=seconds, at=study.now(), rows=rows,
                            summary=summarize(rows)))
                state('completed', stage=stage, candidates=names)
            except BaseException as error:
                state('failed', stage=stage, error=repr(error), detail=traceback.format_exc())
                raise
            finally:
                for m in models.values():
                    m.close()


def alone_baseline(baseline):
    """(model, item) -> what that model did alone in the reported run (seed 17)."""
    out = {}
    for (item_id, provider, _, _), row in baseline.items():
        out[(other(provider), item_id)] = dict(correct=row.get('solo_full_correct') == 'True',
                                               tokens=row.get('solo_full_tokens'))
    return out


def alone(models, cfg, item, model, seed, known=None):
    """One model alone on one item: the question with an empty open thinking and the budget of a reported run."""
    res = solve(models[model], item, cfg[item['dataset']], 'full', '', seed)
    require(bool(res['stages']), 'the question alone does not fit the context')
    st = res['stages'][0]
    require(st['model'] == model and st['prompt'].endswith('<think>\n') and st['prompt'].count('<think>\n') == 1
            and (st['seed'] == study.case_seed(17, item['id'], models[model].spec.key)) == (seed == 17),
            'solo request is not the question with an empty open thinking')
    tr = res.get('additional_trace') or {}
    text = tr.get('text') or ''
    return dict(candidate='alone', item=item['id'], model=model, seed=seed, status=res['status'], gold=item['answer'],
                predicted=res['evaluation'].get('answer'),
                correct=bool(res['status'] == 'completed' and res['evaluation'].get('correct')),
                trace_tokens=len(tr.get('ids') or []), termination=tr.get('termination'),
                room=tr.get('effective_budget'), input_tokens=st.get('input_tokens'), seconds=res['seconds'],
                flags=res.get('flags'), reported_seed_17=known, starts_with=text[:700], ends_with=text[-400:],
                text=text, prompt_sha=rs.sha_text(st['prompt']))


def run_alone(item_ids, model_keys, seeds):
    STORE.mkdir(exist_ok=True)
    with (STORE/'worker.lock').open('a') as single:
        fcntl.flock(single, fcntl.LOCK_EX | fcntl.LOCK_NB)
        data, cfg, _, _, _, _ = rs.prepare()
        items = {i['id']: i for ds in rc.DATASETS for i in data[ds]}
        require(bool(item_ids and seeds and model_keys) and all(i in items for i in item_ids)
                and all(m in (SMALL, LARGE) for m in model_keys), 'unknown item or model')
        known = alone_baseline(rs.baseline_rows())
        todo = [(m, i, s) for m in model_keys for s in seeds for i in item_ids]
        with (base.BASE/'.controlled-pilot.lock').open('a') as gpu:
            state('waiting_for_gpu_lock', stage='alone')
            fcntl.flock(gpu, fcntl.LOCK_EX)
            state('loading_models', stage='alone')
            models, seconds = rc.load_models(cfg)
            try:
                path = STORE/'alone.json'
                rows = study.read_json(path)['rows'] if path.exists() else []
                done = {(r['model'], r['item'], r['seed']) for r in rows}
                for m, i, s in todo:
                    if (m, i, s) in done:
                        continue
                    state('running', stage='alone', rows=len(rows), of=len(todo), item=i, model=m, seed=s)
                    rows.append(alone(models, cfg, items[i], m, s, known.get((m, i))))
                    study.atomic_json(path, dict(stage='alone', budget='full', load_seconds=seconds, at=study.now(),
                                                 rows=rows))
                state('completed', stage='alone')
            except BaseException as error:
                state('failed', stage='alone', error=repr(error), detail=traceback.format_exc())
                raise
            finally:
                for m in models.values():
                    m.close()


def listing(per_group):
    _, _, _, _, _, cells = rs.prepare()
    reqs = requests(cells, rs.baseline_rows())
    count = defaultdict(int)
    for r in reqs:
        count[r['group']+' '+r['cell']['provider']] += 1
    picked = sample(reqs, per_group)
    print(json.dumps(dict(unique_requests=dict(count), sample=[
        dict(group=r['group'], provider=r['cell']['provider'], item=r['cell']['item']['id'], cells=r['cells'],
             prefix_tokens=r['prefix_tokens'], plain_continuation_correct=r['old_correct'],
             receiver_alone=r['receiver_alone'], source_stop=r['cell']['stop']) for r in picked]),
        ensure_ascii=False, indent=1))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['list', 'probe', 'outcome', 'summary', 'alone'])
    parser.add_argument('names', nargs='*')
    parser.add_argument('--per-group', type=int, default=None,
                        help='requests per provider and group (default: 3 for probe and list, all for outcome)')
    parser.add_argument('--groups', nargs='+', choices=GROUPS, default=None, help='only these groups')
    parser.add_argument('--items', nargs='+', default=None,
                        help='item ids, or AIME item numbers (alone: the items to run; probe and outcome: only these)')
    parser.add_argument('--models', nargs='+', choices=[SMALL, LARGE], default=[LARGE], help='alone: which models')
    parser.add_argument('--seeds', nargs='+', type=int, default=[17, 18, 19, 20], help='alone: seeds, 17 first')
    args = parser.parse_args()
    item_ids = ['aime2025/test/'+i if i.isdigit() else i for i in args.items] if args.items else None
    if args.action == 'alone':
        run_alone(item_ids or [], args.models, args.seeds)
    elif args.action == 'list':
        listing(args.per_group or 3)
    elif args.action == 'summary':
        print(json.dumps({stage: summarize([r for n in (args.names or CANDIDATES) for r in read_rows(stage, n)])
                          for stage in BUDGETS}, ensure_ascii=False, indent=1))
    else:
        run(args.action, args.names, args.per_group if args.per_group else 3 if args.action == 'probe' else None,
            args.groups, item_ids)
