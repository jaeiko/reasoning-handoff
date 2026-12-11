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
* The cue hardly changed how much the receiver writes (median 9,492 vs 9,028 tokens for 4B->8B and
  8,365 vs 8,455 for 8B->4B on prefixes without the answer).
* Every cell is one sample and the plain continuation was never sampled twice, so it is unknown how
  many of the 6 gains and 19 losses are chance.

So a candidate prompt is measured here on prefixes whose state is known, before any full run:

  right_track     정답 노출 전 cuts. The provider's reasoning stops right before the answer first
                  appears, and the plain continuation got every one of them right. A working prompt
                  keeps them right.
  finished_wrong  complete provider reasoning (offline 100%) that never reaches the answer. A working
                  prompt lets the receiver notice the error and repair some of them (Q9 "57" is one).
  midway          unfinished reasoning (offline 50%, no answer yet). The receiver has to go on
                  reasoning here, not answer at once.

Stages: `probe` gives each request 300 thinking tokens, to read how the receiver starts. `outcome`
runs right_track and finished_wrong to an answer under a planned cap (a capped answer is still scored).
`list` and `summary` need no model.

References measured with the candidates: `plain` is the plain continuation with the original seed (it
must reproduce the saved answers), and `plain_s18` is the plain continuation with another seed. The
second one gives the number of answers that change by chance alone.

Selection rule, fixed before any outcome row is read. A candidate passes only if it loses no more
right_track answers than `plain_s18` does. Among the passing candidates, the one that repairs more
finished_wrong prefixes wins; on a tie, the one that adds fewer tokens. If no candidate repairs
more than `plain_s18`, that is the result, and no full run starts without the user. The choice uses
AIME prefixes, so the AIME numbers of the chosen prompt are in-sample for that choice; MMLU-Pro is
the out-of-sample check.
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
GROUPS = ('right_track', 'finished_wrong', 'midway')
BUDGETS = dict(probe=dict(right_track=300, finished_wrong=300, midway=300),
               outcome=dict(right_track=8000, finished_wrong=12000))
# Cases read by hand in review_v3; they are always part of a sample.
PINNED = {(SMALL, 'aime2025/test/9'), (SMALL, 'aime2025/test/20'), (SMALL, 'aime2025/test/1'),
          (LARGE, 'aime2025/test/19')}

# The user's wording (12/9), without the two additions review_v3 made ("checking each step carefully"
# and the tail "Checking it against the problem, first,"). The provider-specific part follows the
# feedback: reasoning from the larger model is most likely right, so the smaller receiver checks briefly.
_BODY = ("\n\nBefore continuing, let me first {how}check whether the reasoning so far has been heading in the "
         "right direction for this problem{why}. If it is right, I will take it over as it is and continue "
         "from where it stopped. If it is wrong, I will work out where it went wrong, redo the reasoning from "
         "there, and then give the answer.")
BODY = {SMALL: _BODY.format(how='', why=', because it may contain a mistake'),
        LARGE: _BODY.format(how='briefly ', why='; it is most likely right')}
# The same instruction in the receiver's question turn. The thinking then holds the provider's reasoning
# only, so the receiver's first token continues from exactly where the provider stopped.
NOTE = {
    SMALL: ("Note: the reasoning already in your thinking was started by a smaller model (Qwen3-4B) and stops "
            "partway. First check whether it has been heading in the right direction for this problem. If it "
            "is right, take it over as it is and continue from exactly where it stops. If it is wrong, work "
            "out where it went wrong, redo the reasoning from there, and then give the answer."),
    LARGE: ("Note: the reasoning already in your thinking was started by a larger model (Qwen3-8B) and stops "
            "partway, so it is most likely right. Check its direction only briefly. If it is right, take it "
            "over as it is and continue from exactly where it stops. If it is wrong, work out where it went "
            "wrong, redo the reasoning from there, and then give the answer."),
}
# The provider's reasoning shown in the question turn as another model's attempt; the receiver's thinking
# starts empty. This is a different way to hand the reasoning over (it is no longer the receiver's own
# thought), measured here because the receiver of review_v3 treated the received reasoning as its own.
_ATTEMPT = "\n\n--- reasoning so far ---\n{attempt}\n--- end of the reasoning so far ---"
EXTERNAL = {
    SMALL: ("Another, smaller model (Qwen3-4B) started on this problem. Its reasoning so far stops partway and is "
            "given below. First check whether it has been heading in the right direction for this problem. If it "
            "is right, take it over as it is and continue from exactly where it stops. If it is wrong, work out "
            "where it went wrong, redo the reasoning from there, and then give the answer." + _ATTEMPT),
    LARGE: ("Another, larger model (Qwen3-8B) started on this problem. Its reasoning so far stops partway and is "
            "given below; it is most likely right. Check its direction only briefly. If it is right, take it over "
            "as it is and continue from exactly where it stops. If it is wrong, work out where it went wrong, "
            "redo the reasoning from there, and then give the answer." + _ATTEMPT),
}
NONE = {SMALL: '', LARGE: ''}


def _each(tail, source=BODY):
    return {k: v + tail for k, v in source.items()}


CANDIDATES = {
    # References under the same harness: the plain continuation and the cue of the first review run.
    'plain': dict(cue=NONE, note=NONE),
    'plain_s18': dict(cue=NONE, note=NONE, seed=18),
    'v3': dict(cue=dict(rc.CUES), note=NONE),
    # In-thought cue that ends on a judgement of the received reasoning, not on re-reading the problem.
    'sofar': dict(cue=_each(' So far, the reasoning'), note=NONE),
    'verdict': dict(cue=_each(' My verdict on the reasoning so far:'), note=NONE),
    # Instruction in the question turn; nothing is added to the thinking.
    'note': dict(cue=NONE, note=NOTE),
    # Instruction in the question turn plus a short in-thought start of the check.
    'note_sofar': dict(cue={k: '\n\nBefore continuing, let me check the reasoning so far. So far, the reasoning'
                            for k in (SMALL, LARGE)}, note=NOTE),
    # The provider's reasoning as another model's attempt in the question turn; empty thinking.
    'external': dict(cue=NONE, note=NONE, external=EXTERNAL),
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


def group_of(cell):
    if cell['action'] == 'cut':
        return 'right_track'
    if cell['action'] == 'keep' and cell['method'] == 'offline':
        return {100: 'finished_wrong', 50: 'midway'}.get(int(cell['level']))
    return None


def requests(cells):
    """Unique (receiver, prefix) requests per group, in cell order, with the cells that share each one."""
    out = {}
    for c in cells:
        g, text = group_of(c), prefix_of(c)
        if g is None or not text:
            continue
        key = (other(c['provider']), rs.sha_text(text))
        if key not in out:
            n = c['screened_point']['n'] if c['action'] == 'cut' else c['point']['n']
            out[key] = dict(group=g, cell=c, text=text, prefix_tokens=n, cells=[], key=key,
                            old_correct=bool(c['previous_screened_correct']))
        r = out[key]
        require(r['group'] == g and r['cell']['item']['id'] == c['item']['id'],
                'one prefix belongs to two calibration groups or items')
        r['cells'].append(c['method']+':'+str(c['level']))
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
        note, prefix = external[provider].format(attempt=req['text']), ''
    else:
        prefix = req['text'] + cue
    item = with_note(cell['item'], note)
    res = solve(models[receiver], item, cfg[item['dataset']], budget, prefix, seed)
    shared = dict(candidate=name, group=req['group'], item=cell['item']['id'], provider=provider, receiver=receiver,
                  cells=req['cells'], prefix_tokens=req['prefix_tokens'], prefix_sha=req['key'][1], budget=budget,
                  seed=seed, status=res['status'], gold=cell['item']['answer'], old_correct=req['old_correct'],
                  source_stop=cell['stop'], prefix_tail=req['text'][-300:], seconds=res['seconds'])
    if not res['stages']:  # the prefix plus this cap does not fit the receiver's context
        return dict(shared, cause=res.get('cause'), predicted=None, correct=False, trace_tokens=0,
                    termination='not_sent', starts_with='', ends_with='', prompt_sha=None)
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
                starts_with=text[:700], ends_with=text[-400:], prompt_sha=rs.sha_text(st['prompt']))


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
                        gained=sum(r['correct'] and not r['old_correct'] for r in vs),
                        lost=sum(r['old_correct'] and not r['correct'] for r in vs),
                        median_added_tokens=median(r['trace_tokens'] for r in vs),
                        max_added_tokens=max(r['trace_tokens'] for r in vs),
                        hit_cap=sum(r['termination'] == 'budget' for r in vs),
                        no_added_thought=sum(r['trace_tokens'] == 0 for r in vs)))
    return out


def state(label, **fields):
    study.atomic_json(STORE/'status.json', dict(state=label, pid=os.getpid(), at=study.now(), **fields))


def run(stage, names, per_group):
    require(stage in BUDGETS and names and all(n in CANDIDATES for n in names), 'unknown stage or candidate')
    STORE.mkdir(exist_ok=True)
    with (STORE/'worker.lock').open('a') as single:
        fcntl.flock(single, fcntl.LOCK_EX | fcntl.LOCK_NB)
        _, cfg, _, _, _, cells = rs.prepare()
        todo = [r for r in sample(requests(cells), per_group) if r['group'] in BUDGETS[stage]]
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
                        state('running', stage=stage, candidate=name, rows=len(rows), of=len(todo),
                              item=req['cell']['item']['id'], group=req['group'])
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


def listing(per_group):
    _, _, _, _, _, cells = rs.prepare()
    reqs = requests(cells)
    count = defaultdict(int)
    for r in reqs:
        count[r['group']+' '+r['cell']['provider']] += 1
    picked = sample(reqs, per_group)
    print(json.dumps(dict(unique_requests=dict(count), sample=[
        dict(group=r['group'], provider=r['cell']['provider'], item=r['cell']['item']['id'], cells=r['cells'],
             prefix_tokens=r['prefix_tokens'], plain_continuation_correct=r['old_correct'],
             source_stop=r['cell']['stop']) for r in picked]), ensure_ascii=False, indent=1))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['list', 'probe', 'outcome', 'summary'])
    parser.add_argument('names', nargs='*')
    parser.add_argument('--per-group', type=int, default=None,
                        help='requests per provider and group (default: 3 for probe and list, all for outcome)')
    args = parser.parse_args()
    if args.action == 'list':
        listing(args.per_group or 3)
    elif args.action == 'summary':
        print(json.dumps({stage: summarize([r for n in (args.names or CANDIDATES) for r in read_rows(stage, n)])
                          for stage in BUDGETS}, ensure_ascii=False, indent=1))
    else:
        run(args.action, args.names, args.per_group if args.per_group else 3 if args.action == 'probe' else None)
