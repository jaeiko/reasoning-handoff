"""Read the receiver's judgement as a probability, then branch (12/13). Diagnostic.

Why this exists. gate_branch.py let the receiver write its decision. Tested on AIME Q8, Q10, Q17 and Q26
(39 unique requests per gate):

* word           31 KEEP, 0 DISCARD, 8 requests closed the thinking without a token. The 8B also kept the 4B's
                 Q10 reasoning, which the plain continuation gets wrong, once while naming the contradiction
                 itself ("despite the discrepancy with the problem's specified form").
* word_external  39 of 39 closed the thinking without a token. What follows the thinking is under the answer
                 grammar, so a decision cannot be written there.
* check          6 of 6 went on solving and wrote no decision line in 800 tokens (stopped there).

So a written decision is either not there or always KEEP. Here nothing is generated. The receiver gets a
question with two possible replies, and the probabilities of the next token are read in one forward pass.

  doubt = log P(negative reply) - log P(positive reply)

DISCARD when doubt > threshold; the threshold is 0 (the negative reply is the more likely one) unless another
one is named. The branches and their saved costs are those of gate_branch.py: KEEP is the plain continuation,
DISCARD is the receiver alone. The time of the forward pass is counted as the cost of the decision.

Probes. `think_path` writes the question into the receiver's thinking after the received reasoning. The
`judge_*` probes show the reasoning in the question turn as another model's attempt and ask with the thinking
closed: `judge_path` (is it on a correct path, Yes or No), `judge_path_neutral` (the same without naming the
other model's size) and `judge_keep` (A keep or B discard).

Limits. `sweep` looks for the threshold on the cells it is scored on; its leave-one-item-out line chooses
the threshold on the other items. The 7 cells of an item are not independent, and the solo branch is one
sample (seed 17).

Result on AIME (244 unique prefixes, 420 cells). The doubt separates prefixes whose continuation is wrong
(AUROC 0.78 to 0.80 with the `judge_path` probes, 0.65 with `think_path`) but hardly those that the receiver
solves alone (0.55 to 0.62 for 4B->8B): of the 62 4B->8B cells with a wrong continuation, 46 are on items the
8B does not solve alone either. `think_path` at threshold 0 gives 155 right of 210 for 4B->8B (plain 148, 8B
alone 161) at 772 s to the answer (plain 658, alone 673), because a DISCARD pays for the provider's time and
for the whole solo run.

`--dataset mmlupro` runs the same probes on the MMLU-Pro prefixes that fixed_receiver_on delivered (original
cuts; no 정답 노출 전 screening exists for that set; 51 of the 70 items, the others were not run before the
12/9 stop), as a check outside the items the thresholds were read on.
"""
import argparse
import fcntl
import json
import math
import os
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import gate_branch as gb

cal, rc, rs, base, study = gb.cal, gb.rc, gb.rs, gb.base, gb.study
ctl = study.ctl
require, other = gb.require, gb.other
SMALL, LARGE = gb.SMALL, gb.LARGE
STORE = HERE/'probe'

NOTE = (" An unfinished thought, or a doubt that the reasoning raises itself, does not make it wrong; a wrong "
        "reading of the problem or a wrong setup does.")
_THINK = ("\n\nBefore continuing, one check of the reasoning so far{why}. Is the reasoning so far on a correct path "
          "to the answer of this problem?" + NOTE + " Answer (Yes or No):")
_PATH = ("Do not solve the problem. Is this reasoning on a correct path to the answer of the problem?" + NOTE
         + " Reply with one word: Yes or No.")
_KEEP = ("Do not solve the problem. Which is better: (A) keep this reasoning and continue from where it stops, or "
         "(B) discard it and solve the problem again from the problem statement?" + NOTE
         + " Reply with one letter: A or B.")
_NEUTRAL = ("Another model worked on this problem. Its reasoning so far is given below; it may stop partway."
            + gb._ATTEMPT)
YES_NO = dict(positive=('Yes', ' Yes'), negative=('No', ' No'))
PROBES = {
    'think_path': dict(YES_NO, cue=gb._each(_THINK)),
    'judge_path': dict(YES_NO, shown=gb.SHOWN, ask=_PATH),
    'judge_path_neutral': dict(YES_NO, shown={SMALL: _NEUTRAL, LARGE: _NEUTRAL}, ask=_PATH),
    'judge_keep': dict(positive=('A', ' A'), negative=('B', ' B'), shown=gb.SHOWN, ask=_KEEP),
}
CLOSED = '<think>\n\n</think>\n\n'


def prompt_of(model, cell, text, probe):
    """The receiver's input for one probe; the next token after it is the reply."""
    spec, provider, item = PROBES[probe], cell['provider'], cell['item']
    if 'cue' in spec:
        cue = spec['cue'][provider]
        prompt = ctl.think_prompt(model.tokenizer, model.spec, study.question_prompt(item, 3), text + cue)
        require(prompt.endswith('<think>\n' + text + cue + '\n') and prompt.count('<think>\n') == 1,
                'probe lost the prefix or the open thinking')
        return prompt[:-1]  # the reply follows the colon on the same line
    shown = spec['shown'][provider].format(attempt=text)
    prompt = study.make_prompt(model.tokenizer, model.spec, item['question'] + '\n\n' + shown + '\n\n' + spec['ask'],
                               False)
    head = prompt[:-len(CLOSED)]
    require(prompt.endswith(CLOSED) and '<think>' not in head and head.count(shown) == 1,
            'the received reasoning is not where this probe puts it')
    return prompt


def option_ids(tokenizer, forms):
    """First token of every written form of one reply."""
    return sorted({tokenizer.encode(f, add_special_tokens=False)[0] for f in forms})


def next_token(model, prompt, chunk, ids):
    """Log-probabilities of `ids` as the next token after `prompt`: one forward pass, nothing is sampled."""
    torch = model.torch
    torch.cuda.synchronize(model.device)
    started = time.perf_counter()
    inputs = model.tokenizer(prompt, return_tensors='pt', add_special_tokens=False).to(model.device)
    n = inputs['input_ids'].shape[-1]
    options = {'prefill_chunk_size': chunk} if chunk and n > chunk else {}
    pad = model.tokenizer.pad_token_id if model.tokenizer.pad_token_id is not None else model.tokenizer.eos_token_id
    with torch.inference_mode():
        out = model.model.generate(**inputs, do_sample=False, max_new_tokens=1, output_logits=True,
                                   return_dict_in_generate=True, pad_token_id=pad, **options)
        logp = torch.log_softmax(out.logits[0][0].float(), dim=-1)
        top = int(logp.argmax())
        values = {i: float(logp[i]) for i in ids}
    torch.cuda.synchronize(model.device)
    return dict(logp=values, top=top, top_logp=float(logp[top]), input_tokens=n,
                seconds=time.perf_counter() - started)


def _log_sum(values):
    peak = max(values)
    return peak + math.log(sum(math.exp(v - peak) for v in values))


def ask(models, cfg, req, probe):
    """One probe of one received prefix."""
    spec, cell = PROBES[probe], req['cell']
    provider, receiver = cell['provider'], other(cell['provider'])
    model = models[receiver]
    prompt = prompt_of(model, cell, req['text'], probe)
    yes, no = option_ids(model.tokenizer, spec['positive']), option_ids(model.tokenizer, spec['negative'])
    require(not set(yes) & set(no), 'the two replies start with the same token')
    n = len(model.tokenizer.encode(prompt, add_special_tokens=False))
    shared = dict(gate=probe, item=cell['item']['id'], provider=provider, receiver=receiver, cells=req['cells'],
                  prefix_tokens=req['prefix_tokens'], prefix_sha=req['key'][1], input_tokens=n, trace_tokens=0,
                  prompt_sha=rs.sha_text(prompt), prefix_tail=req['text'][-300:])
    if n + 1 > ctl.context_limit(model):  # no room for the reply
        return dict(shared, status='not_sent', seconds=0.0, doubt=None)
    got = next_token(model, prompt, cfg[cell['item']['dataset']]['prefill_chunk_size'], yes + no)
    require(got['input_tokens'] == n, 'the probe was not the prompt that was checked')
    positive, negative = _log_sum([got['logp'][i] for i in yes]), _log_sum([got['logp'][i] for i in no])
    return dict(shared, status='completed', seconds=got['seconds'], logp_positive=positive, logp_negative=negative,
                doubt=negative - positive, mass=math.exp(positive) + math.exp(negative),
                top=model.tokenizer.decode([got['top']]), top_logp=got['top_logp'],
                reply_tokens=dict(positive=[model.tokenizer.decode([i]) for i in yes],
                                  negative=[model.tokenizer.decode([i]) for i in no]))


AIME, MMLU = study.DATA


def result_file(probe, dataset=AIME):
    return STORE/('probe-' + ('' if dataset == AIME else dataset + '-') + probe + '.json')


def read_rows(probe, dataset=AIME):
    path = result_file(probe, dataset)
    return study.read_json(path)['rows'] if path.exists() else []


def cells_of(dataset=AIME):
    """(configs, cells). AIME: the 정답 노출 전 cells of the review run. MMLU-Pro: what fixed_receiver_on delivered."""
    if dataset == AIME:
        _, cfg, _, _, _, cells = rs.prepare()
        return cfg, cells
    require(dataset == MMLU, 'unknown dataset')
    data, cfg, _, original = base.setup()
    saved = study.Study(base.HERE, base.ARCHIVE, data, cfg, original, (), {})
    index = rc.original_index(saved, rc.FIXED)
    baseline = rs.baseline_rows()
    cells = []
    for item in data[dataset]:
        plan = list(rc.cohort(item))
        rows = [baseline.get((item['id'], provider, method, int(level))) for provider, method, level in plan]
        if not any(rows):
            continue  # fixed_receiver_on was stopped on 12/9 before this item (51 of the 70 items have rows)
        require(all(rows), 'fixed_receiver_on rows of one item are incomplete')
        for (provider, method, level), old in zip(plan, rows):
            point, _, source_ref, _ = rc.saved_point(saved, item, provider, method, level, index)
            require(old['source_ref'] == source_ref, 'fixed_receiver_on row belongs to another source')
            cells.append(dict(item=item, provider=provider, method=method, level=level, point=point,
                              action='keep' if point.get('text') else 'no_delivery',
                              previous_screened_correct=old['correct'] == 'True'))
    return cfg, cells


def decided(rows, threshold=0.0):
    """The rows with the decision this threshold gives; a probe that was not sent stays undecided (KEEP)."""
    return [dict(r, decision=None if r.get('doubt') is None else 'DISCARD' if r['doubt'] > threshold else 'KEEP')
            for r in rows]


def score(cells, baseline, rows, threshold=0.0):
    return gb.score(cells, baseline, decided(rows, threshold), None)


def table(cells, baseline, rows):
    """One line per judged cell: the doubt of its prefix and what each branch gives it."""
    by_prefix = {(r['receiver'], r['prefix_sha']): r for r in rows if r.get('doubt') is not None}
    out = []
    for c in cells:
        text = cal.prefix_of(c)
        row = by_prefix.get((other(c['provider']), rs.sha_text(text))) if text else None
        if row is None:
            continue
        b = gb.branches(c, baseline[(c['item']['id'], c['provider'], c['method'], int(c['level']))])
        out.append(dict(direction=c['provider']+'->'+other(c['provider']), item=c['item']['id'],
                        cell=c['method']+':'+str(c['level']), prefix=row['prefix_sha'], doubt=row['doubt'],
                        keep=b['keep'], discard=b['discard']))
    return out


def at(lines, threshold):
    """(right answers, receiver tokens) when every line follows this threshold."""
    right = tokens = 0
    for line in lines:
        took = line['discard'] if line['doubt'] > threshold else line['keep']
        right += took['correct']
        tokens += took['tokens']
    return right, tokens


def thresholds(lines):
    """Every threshold that changes a decision: below all doubts (all DISCARD), between neighbours, above all."""
    values = sorted({line['doubt'] for line in lines})
    if not values:
        return []
    return [values[0] - 1.0] + [(a + b)/2 for a, b in zip(values, values[1:])] + [values[-1] + 1.0]


def best(lines):
    """The threshold with the most right answers; among those the fewest receiver tokens, then the one nearest 0."""
    made = [(t,) + at(lines, t) for t in thresholds(lines)]
    return min(made, key=lambda m: (-m[1], m[2], abs(m[0]))) if made else None


def auroc(scored):
    """P(doubt of a positive > doubt of a negative), ties as a half; `scored` is (doubt, is_positive)."""
    yes = [d for d, flag in scored if flag]
    no = [d for d, flag in scored if not flag]
    if not yes or not no:
        return None
    return sum((a > b) + 0.5*(a == b) for a in yes for b in no) / (len(yes)*len(no))


def sweep(lines):
    """Per direction: how well the doubt separates the prefixes, and what a threshold can give."""
    out = {}
    for direction in sorted({line['direction'] for line in lines}):
        mine = [line for line in lines if line['direction'] == direction]
        prefixes = {line['prefix']: line for line in mine}.values()
        held = [0, 0]
        for item in sorted({line['item'] for line in mine}):
            rest = [line for line in mine if line['item'] != item]
            chosen = best(rest)
            got = at([line for line in mine if line['item'] == item], chosen[0] if chosen else math.inf)
            held = [held[0] + got[0], held[1] + got[1]]
        found = best(mine)
        out[direction] = dict(
            cells=len(mine), prefixes=len(prefixes),
            keep_all=at(mine, math.inf), discard_all=at(mine, -math.inf), threshold_0=at(mine, 0.0),
            best_threshold=found and dict(threshold=found[0], right=found[1], tokens=found[2]),
            leave_one_item_out=held,
            auroc_continuation_wrong=auroc([(p['doubt'], not p['keep']['correct']) for p in prefixes]),
            auroc_discard_helps=auroc([(p['doubt'], p['discard']['correct'] and not p['keep']['correct'])
                                       for p in prefixes]),
            prefixes_continuation_wrong=sum(not p['keep']['correct'] for p in prefixes),
            prefixes_discard_helps=sum(p['discard']['correct'] and not p['keep']['correct'] for p in prefixes),
            doubt_above_0=sum(p['doubt'] > 0 for p in prefixes))
    return out


def state(label, **fields):
    study.atomic_json(STORE/'status.json', dict(state=label, pid=os.getpid(), at=study.now(), **fields))


def run(probes, items=None, dataset=AIME):
    """Probe every unique first-pass prefix; saved rows are not asked again."""
    require(bool(probes) and all(p in PROBES for p in probes), 'unknown probe')
    STORE.mkdir(parents=True, exist_ok=True)
    with (STORE/'worker.lock').open('a') as single:
        fcntl.flock(single, fcntl.LOCK_EX | fcntl.LOCK_NB)
        cfg, cells = cells_of(dataset)
        todo = [r for r in gb.requests(cells) if items is None or r['cell']['item']['id'] in items]
        require(bool(todo), 'no request is left for these items')
        with (base.BASE/'.controlled-pilot.lock').open('a') as gpu:
            state('waiting_for_gpu_lock', probes=probes)
            fcntl.flock(gpu, fcntl.LOCK_EX)
            state('loading_models', probes=probes)
            models, seconds = rc.load_models(cfg)
            try:
                for probe in probes:
                    rows = read_rows(probe, dataset)
                    done = {(r['receiver'], r['prefix_sha']) for r in rows}
                    for req in todo:
                        if req['key'] in done:
                            continue
                        state('running', probe=probe, probes=probes, dataset=dataset, rows=len(rows),
                              of=len(todo), item=req['cell']['item']['id'])
                        rows.append(ask(models, cfg, req, probe))
                        spec = PROBES[probe]
                        study.atomic_json(result_file(probe, dataset), dict(
                            probe=probe, dataset=dataset, cue=spec.get('cue'), shown=spec.get('shown'),
                            ask=spec.get('ask'),
                            positive=spec['positive'], negative=spec['negative'], load_seconds=seconds,
                            at=study.now(), rows=rows))
                state('completed', probes=probes)
            except BaseException as error:
                state('failed', error=repr(error), detail=traceback.format_exc())
                raise
            finally:
                for m in models.values():
                    m.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['run', 'score', 'sweep'])
    parser.add_argument('probes', nargs='*')
    parser.add_argument('--items', nargs='+', type=int, default=None, help='only these AIME item numbers')
    parser.add_argument('--threshold', type=float, default=0.0)
    parser.add_argument('--dataset', choices=[AIME, MMLU], default=AIME)
    args = parser.parse_args()
    if args.action == 'run':
        require(not args.items or args.dataset == AIME, '--items names AIME items')
        run(args.probes, ['aime2025/test/%d' % n for n in args.items] if args.items else None, args.dataset)
    else:
        _, planned = cells_of(args.dataset)
        solo = rs.baseline_rows()
        names = args.probes or sorted(PROBES)
        if args.action == 'score':
            made = {p: score(planned, solo, read_rows(p, args.dataset), args.threshold) for p in names}
        else:
            made = {p: sweep(table(planned, solo, read_rows(p, args.dataset))) for p in names}
        print(json.dumps(made, ensure_ascii=False, indent=1))
