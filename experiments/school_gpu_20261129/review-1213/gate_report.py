"""Read the records of gate_run.py. Nothing is generated here.

`score` and `sweep` use only what gate_run.py generated (the receiver alone, the probes, the continuation)
and the provider's saved time up to the cut. `saved` sets the new records beside the saved receiver rows
that gate_probe.py had counted from, and `look` prints one item's requests for reading.

What a cell costs. Time to the answer = the provider's time up to the cut + the probe + the branch that
was taken; the receiver alone is its own request and nothing else. Receiver tokens are the tokens the
receiver generated (reasoning and answer); the question and the prefix it reads are not counted, on either
branch. (gate_branch.branches had counted the saved solo run with its input tokens and the continuation
without; see `saved`.)

    python review-1213/gate_report.py progress
    python review-1213/gate_report.py score [--dataset mmlupro] [--probe judge_path --threshold -9.13]
    python review-1213/gate_report.py sweep | saved | look --receiver qwen3_8b --item 10
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import gate_branch as gb
import gate_probe as gp
import gate_run as gr

cal, rs, study = gp.cal, gp.rs, gp.study
require, other = gp.require, gp.other
AIME, MMLU = gp.AIME, gp.MMLU
COUNTS = ('cells', 'judged', 'KEEP', 'DISCARD', 'gate', 'plain_continuation', 'receiver_alone', 'better_branch',
          'only_keep_is_right', 'only_keep_is_right_and_taken', 'only_discard_is_right',
          'only_discard_is_right_and_taken')


def stores(folder):
    """The records of both receivers; the folder has to be one that the plan as it is now can read."""
    return {m: gr.records(folder, m) for m in study.MODEL_KEYS}


def records(files, dataset, cell, probe):
    """(alone, continued, probe) records of one cell; None where one is not generated yet or there is no prefix."""
    text = cal.prefix_of(cell)
    if not text:
        return None
    receiver, item_id = other(cell['provider']), cell['item']['id']
    keys = gr.keys_of(dataset, item_id, receiver, rs.sha_text(text))
    found = (files[receiver].read('alone', gr.keys_of(dataset, item_id, receiver)['alone']),
             files[receiver].read('continued', keys['continued']), files[receiver].read('probe', keys[probe]))
    return found if all(found) else None


def lines(files, dataset, cells, probe):
    """One line per cell whose records are complete: the doubt of its prefix and both branches of this run."""
    out, left = [], Counter()
    for c in cells:
        if not cal.prefix_of(c):
            left['no_prefix'] += 1
            continue
        got = records(files, dataset, c, probe)
        if got is None:
            left['not_generated_yet'] += 1
            continue
        alone, continued, asked = got
        point = c['screened_point'] if c['action'] == 'cut' else c['point']
        out.append(dict(
            direction=c['provider']+'->'+other(c['provider']), item=c['item']['id'],
            cell=c['method']+':'+str(c['level']), prefix=continued['prefix_sha'], doubt=asked['doubt'],
            probe_seconds=asked['seconds'], donor_seconds=point['cost']['seconds'],
            keep=dict(correct=continued['correct'], seconds=continued['seconds'], tokens=continued['output_tokens']),
            discard=dict(correct=alone['correct'], seconds=alone['seconds'], tokens=alone['output_tokens'])))
    return out, dict(left)


def discards(line, threshold):
    """DISCARD when the doubt is above the threshold; a probe that could not be sent keeps the reasoning."""
    return line['doubt'] is not None and line['doubt'] > threshold


def tally(made, threshold=0.0, cells=None):
    """Per direction: right answers, time to the answer and receiver tokens of the rule and of both branches."""
    out = {}
    for direction in sorted({l['direction'] for l in made}):
        t = Counter(dict.fromkeys(COUNTS, 0))
        seconds, tokens = Counter(), Counter()
        if cells is not None:
            t['cells'] = sum(c['provider']+'->'+other(c['provider']) == direction for c in cells)
        for l in made:
            if l['direction'] != direction:
                continue
            drop = discards(l, threshold)
            took, keep, alone = (l['discard'] if drop else l['keep']), l['keep'], l['discard']
            t['judged'] += 1
            t['DISCARD' if drop else 'KEEP'] += 1
            t['gate'] += bool(took['correct'])
            t['plain_continuation'] += bool(keep['correct'])
            t['receiver_alone'] += bool(alone['correct'])
            t['better_branch'] += bool(keep['correct'] or alone['correct'])
            if bool(keep['correct']) != bool(alone['correct']):
                need = 'keep' if keep['correct'] else 'discard'
                t['only_'+need+'_is_right'] += 1
                t['only_'+need+'_is_right_and_taken'] += (need == 'discard') == drop
            seconds['gate'] += l['donor_seconds'] + l['probe_seconds'] + took['seconds']
            seconds['plain_continuation'] += l['donor_seconds'] + keep['seconds']
            seconds['receiver_alone'] += alone['seconds']
            tokens['gate'] += took['tokens']
            tokens['plain_continuation'] += keep['tokens']
            tokens['receiver_alone'] += alone['tokens']
        n = t['judged']
        out[direction] = dict(t, mean_seconds_to_answer={k: v/n for k, v in seconds.items()},
                              mean_receiver_tokens={k: v/n for k, v in tokens.items()})
    return out


def sweep(made):
    """gate_probe.sweep on the lines of this run (a line without a doubt always keeps, so it is left out)."""
    return gp.sweep([l for l in made if l['doubt'] is not None])


def saved(files, dataset, cells, baseline):
    """Per direction: the new records beside the saved receiver rows (same answer? same number of tokens?).

    `alone` and `continued_newline` (a whole reasoning) ask what the saved rows asked, so they should repeat
    them. `continued_direct` (a reasoning cut partway) is the new seam against the old one on the same prefix.
    The saved continuation counts the tokens the receiver generated. The saved solo run counts its input
    tokens too, so the new solo record is compared as input + output. A prefix that several cells share was
    saved once per cell, and the row of an online cell counts one token more than the row of the offline cell
    for the same continuation (AIME Q9 and Q29, both receivers: 406/405, 351/350, 418/417, 81/80); the new
    record has the saved number of tokens when it has that of any of these rows.
    """
    found = {}
    for c in cells:
        old = baseline.get((c['item']['id'], c['provider'], c['method'], int(c['level'])))
        got = records(files, dataset, c, gr.RULE['probe']) if old is not None else None
        if got is None:
            continue
        alone, continued, _ = got
        receiver = other(c['provider'])
        # an AIME cell carries what its 정답 노출 전 continuation gave; an MMLU-Pro cell reads it from the saved row
        b = gb.branches(dict(c, previous_screened_correct=c.get('previous_screened_correct',
                                                                  old.get('correct') == 'True')), old)
        for kind, key, new_right, new_tokens in (
                ('continued_' + continued['seam'], (receiver, continued['prefix_sha']), continued['correct'],
                 continued['output_tokens']),
                ('alone', (receiver, c['item']['id']), alone['correct'],
                 alone['input_tokens'] + alone['output_tokens'])):
            entry = found.setdefault((kind,) + key, dict(direction=c['provider']+'->'+receiver, kind=kind,
                                                         right=new_right, tokens=new_tokens, rows=[]))
            entry['rows'].append(b['discard' if kind == 'alone' else 'keep'])
    out = {}
    for e in found.values():
        t, kind, first = out.setdefault(e['direction'], Counter()), e['kind'], e['rows'][0]
        t[kind] += 1
        t[kind+'_same_answer_correctness'] += bool(e['right']) == bool(first['correct'])
        t[kind+'_same_token_count'] += any(e['tokens'] == row['tokens'] for row in e['rows'])
        t[kind+'_right_now'] += bool(e['right'])
        t[kind+'_right_saved'] += bool(first['correct'])
    return {k: dict(v) for k, v in out.items()}


def progress(files, dataset, cells):
    """How much of one dataset is generated, per receiver."""
    out = {}
    for receiver in study.MODEL_KEYS:
        grouped = gr.by_item(cells, receiver)
        items, reqs = list(grouped), [r for _, found in grouped.values() for r in found]
        t = Counter(items=len(items), prefixes=len(reqs))
        t['alone'] = sum(files[receiver].read('alone', gr.keys_of(dataset, i, receiver)['alone']) is not None
                         for i in items)
        for r in reqs:
            keys = gr.keys_of(dataset, r['cell']['item']['id'], receiver, r['key'][1])
            t['continued'] += files[receiver].read('continued', keys['continued']) is not None
            t['probed'] += all(files[receiver].read('probe', keys[p]) is not None for p in gr.PROBES)
        out[receiver] = dict(t)
    return out


def look(files, dataset, cells, receiver, item_id, width=240):
    """One item as this receiver saw it: the solo run, and per received prefix the probes and the continuation."""
    def short(row):
        return dict(sent=row['sent'], status=row['status'], correct=row['correct'], predicted=row['predicted'],
                    gold=row['gold'], output_tokens=row['output_tokens'], seconds=round(row['seconds'], 1),
                    termination=row['termination'], flags=row['flags'], starts=row['text'][:width],
                    ends=row['text'][-width:])
    alone = files[receiver].read('alone', gr.keys_of(dataset, item_id, receiver)['alone'])
    out = dict(item=item_id, receiver=receiver, alone=short(alone) if alone else None, prefixes=[])
    for r in gr.by_item(cells, receiver)[item_id][1]:
        keys = gr.keys_of(dataset, item_id, receiver, r['key'][1])
        continued = files[receiver].read('continued', keys['continued'])
        asked = {p: files[receiver].read('probe', keys[p]) for p in gr.PROBES}
        out['prefixes'].append(dict(
            cells=r['cells'], screening=r['cell']['action'], seam=r['seam'], prefix_tokens=r['prefix_tokens'],
            prefix_ends=r['text'][-width:],
            doubt={p: None if a is None or a['doubt'] is None else round(a['doubt'], 2) for p, a in asked.items()},
            top={p: None if a is None else a.get('top') for p, a in asked.items()},
            mass={p: None if a is None or a.get('mass') is None else round(a['mass'], 3) for p, a in asked.items()},
            continued=short(continued) if continued else None))
    return out


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['progress', 'score', 'sweep', 'saved', 'look'])
    parser.add_argument('--dataset', choices=[AIME, MMLU], default=AIME)
    parser.add_argument('--probe', choices=gr.PROBES, default=gr.RULE['probe'])
    parser.add_argument('--threshold', type=float, default=gr.RULE['threshold'])
    parser.add_argument('--store', default=gr.STORE.name)
    parser.add_argument('--receiver', choices=study.MODEL_KEYS)
    parser.add_argument('--item', type=int)
    args = parser.parse_args()
    found = stores(HERE/args.store)
    _, planned = gr.cells_of(args.dataset)
    if args.action == 'progress':
        made = progress(found, args.dataset, planned)
    elif args.action == 'saved':
        made = saved(found, args.dataset, planned, rs.baseline_rows())
    elif args.action == 'look':
        require(args.receiver is not None and args.item is not None, 'name --receiver and --item')
        made = look(found, args.dataset, planned, args.receiver, gr.ITEM_ID[args.dataset] % args.item)
    else:
        got, left = lines(found, args.dataset, planned, args.probe)
        made = dict(probe=args.probe, left_out=left)
        if args.action == 'score':
            made.update(threshold=args.threshold, directions=tally(got, args.threshold, planned))
        else:
            made.update(directions=sweep(got))
    print(json.dumps(made, ensure_ascii=False, indent=1))
