"""Does the line break after the received reasoning make the receiver stop thinking? (12/13 evening) Diagnostic.

The pinned prompt of every handoff with the receiver's thinking on is

    "<think>\n" + received reasoning + "\n"

In Qwen3's format a finished reasoning is followed by "\n</think>". So after a reasoning that is cut in the
middle of a sentence, the inserted "\n" puts the receiver exactly where a closing tag usually comes. In the
saved MMLU-Pro rows of fixed_receiver_on the receiver wrote no reasoning at all (12 tokens or fewer: the
closing tag and the answer) on 267 of the 515 handoffs whose reasoning was cut partway, and those were right
less often (4B->8B 107 of 158, 8B->4B 50 of 109) than the ones where it went on (79 of 100, 102 of 137).
On AIME this did not happen on a cut reasoning (0 of 242).

This test continues the same received reasoning with the seam changed and everything else as in gate_run.py
(thinking on, budget 'full', seed 17):

  newline  the pinned prompt (what gate_run.py asks)
  direct   the received reasoning with nothing after it: the receiver writes on from the cut itself

Only prefixes that are cut partway are asked (a whole reasoning is followed by its own end, the line break
is right there). Records are one JSON file per receiver; a saved record is not generated again.

    python -u review-1213/seam_test.py run qwen3_8b --items 25 31 [--dataset mmlupro] [--seams direct]
    python review-1213/seam_test.py report
"""
import argparse
import fcntl
import json
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import gate_run as gr

rc, rs, base, study, ctl = gr.rc, gr.rs, gr.base, gr.study, gr.ctl
require, other = gr.require, gr.other
AIME, MMLU = gr.AIME, gr.MMLU
STORE = HERE/'seam-test'
SEAMS = ('newline', 'direct')
NO_REASONING = 12  # generated tokens: the closing tag and the answer, nothing else


def whole(req):
    """True when the prefix is the provider's whole reasoning in every cell that sends it."""
    def one(label):
        method, level = label.split(':')
        return (method == 'offline' and int(level) == 100) or (method == 'online' and req['prefix_tokens'] < int(level))
    return all(one(label) for label in req['cells'])


def prompt_of(model, item, prefix, seam):
    pinned = ctl.think_prompt(model.tokenizer, model.spec, study.question_prompt(item, 3), prefix)
    require(bool(prefix) and pinned.endswith('<think>\n' + prefix + '\n') and pinned.count('<think>\n') == 1,
            'the pinned prompt is not the question with the prefix in the open thinking')
    return pinned if seam == 'newline' else pinned[:-1]


def continue_from(models, cfg, item, receiver, prefix, seam):
    """One continuation; `seam` chooses what stands between the received reasoning and the receiver's own."""
    require(seam in SEAMS, 'unknown seam')
    model = models[receiver]
    planned = prompt_of(model, item, prefix, seam)
    pinned = ctl.think_prompt
    ctl.think_prompt = lambda tokenizer, spec, question, pre='': (
        planned if pre == prefix else pinned(tokenizer, spec, question, pre))
    try:
        res = study.solve(model, item, cfg[item['dataset']], 'full', prefix)
    finally:
        ctl.think_prompt = pinned
    row = dict(dataset=item['dataset'], item=item['id'], receiver=receiver, seam=seam, seed=17, gold=item['answer'],
               status=res['status'], seconds=res['seconds'], flags=res.get('flags'),
               observations=res.get('observations'))
    if not res['stages']:
        return dict(row, sent=False, cause=res.get('cause'), predicted=None, correct=False, output_tokens=0,
                    trace_tokens=0, termination='not_sent', starts='', ends='')
    require(len(res['stages']) == 1, 'thinking and answer are one request in the pinned solver')
    st = res['stages'][0]
    require(st['prompt'] == planned and st['model'] == receiver
            and st['seed'] == study.case_seed(17, item['id'], model.spec.key), 'the request is not the planned one')
    tr = res.get('additional_trace') or {}
    _, out = rc.stage_counts(res['stages'])
    text = tr.get('text') or ''
    return dict(row, sent=True, cause=None, predicted=res['evaluation'].get('answer'),
                correct=bool(res['status'] == 'completed' and res['evaluation'].get('correct')), output_tokens=out,
                trace_tokens=len(tr.get('ids') or []), termination=tr.get('termination'), starts=text[:300],
                ends=text[-300:], prompt_sha=rs.sha_text(planned))


def key_of(row):
    return '|'.join((row['dataset'], row['item'], row['receiver'], row['prefix_sha'], row['seam']))


def run(receiver, dataset, numbers, seams, folder):
    folder.mkdir(parents=True, exist_ok=True)
    path = folder/(receiver + '.json')
    with (folder/(receiver + '.lock')).open('a') as single:
        fcntl.flock(single, fcntl.LOCK_EX | fcntl.LOCK_NB)
        done = study.read_json(path) if path.exists() else {}
        cfg, cells = gr.cells_of(dataset)
        items = gr.by_item(cells, receiver)
        chosen = [gr.ITEM_ID[dataset] % n for n in numbers]
        require(all(i in items for i in chosen), 'unknown item')
        with (base.BASE/'.controlled-pilot.lock').open('a+') as gpu:
            fcntl.flock(gpu, fcntl.LOCK_SH)
            models, _ = gr.load(cfg, [receiver])
            try:
                for item_id in chosen:
                    item, reqs = items[item_id]
                    for req in reqs:
                        if whole(req):
                            continue
                        for seam in seams:
                            shared = dict(prefix_sha=req['key'][1], prefix_tokens=req['prefix_tokens'],
                                          cells=req['cells'], provider=req['cell']['provider'],
                                          prefix_ends=req['text'][-200:])
                            key = key_of(dict(shared, dataset=dataset, item=item_id, receiver=receiver, seam=seam))
                            if key in done:
                                continue
                            done[key] = dict(continue_from(models, cfg, item, receiver, req['text'], seam), **shared)
                            study.atomic_json(path, done)
                            print(json.dumps({k: done[key][k] for k in ('item', 'cells', 'seam', 'correct',
                                                                        'output_tokens', 'seconds')}), flush=True)
            finally:
                for m in models.values():
                    m.close()


def report(folder):
    """Per receiver and seam: how many continuations wrote no reasoning, and how many are right."""
    out = {}
    for path in sorted(folder.glob('*.json')):
        for row in study.read_json(path).values():
            t = out.setdefault(row['provider'] + '->' + row['receiver'] + ' ' + row['seam'], Counter())
            none = row['output_tokens'] <= NO_REASONING
            t['asked'] += 1
            t['right'] += bool(row['correct'])
            t['no_reasoning'] += none
            t['no_reasoning_right'] += none and bool(row['correct'])
            t['generated_tokens'] += row['output_tokens']
    print(json.dumps({k: dict(v) for k, v in sorted(out.items())}, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['run', 'report'])
    parser.add_argument('receiver', nargs='?', choices=study.MODEL_KEYS)
    parser.add_argument('--dataset', choices=[AIME, MMLU], default=MMLU)
    parser.add_argument('--items', nargs='+', type=int, default=[])
    parser.add_argument('--seams', nargs='+', choices=SEAMS, default=list(SEAMS))
    parser.add_argument('--store', default=STORE.name)
    args = parser.parse_args()
    if args.action == 'report':
        report(HERE/args.store)
    else:
        require(args.receiver is not None and bool(args.items), 'name the receiver and the items')
        run(args.receiver, args.dataset, args.items, tuple(args.seams), HERE/args.store)
