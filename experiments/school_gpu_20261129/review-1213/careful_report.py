"""The reviewed continuation of careful_run.py beside the plain continuation and the receiver alone (no model).

    python careful_report.py progress [--cue user] [--dataset aime2025|mmlupro] [--store careful-user] [--main run]
    python careful_report.py table    [same options]
    python careful_report.py lines    [same options]
    python careful_report.py look --receiver qwen3_8b --item 10 [same options]

One line per experiment (an item at one handoff point in one direction) whose reviewed record is generated:

  reviewed  the received reasoning, the review cue, and what the receiver wrote after it (careful_run.py).
  plain     gate_run.py's `continued` record of the same prefix: the same request without the cue. None where
            it is not generated (the 8B receiver of gate_run.py was stopped on 12/14 after 64 of them).
  alone     the receiver from the problem statement (gate_run.py's `alone` record). None where it is not
            generated yet; such a line is counted in `reviewed` only.
  saved     the saved run of the same prefix: the old seam and no cue. None where no row is saved.
  provider_right   whether the provider's own full solo run, the run the received reasoning was cut from,
            ended on the right answer (the saved row; else the provider's solo record in gate_run.py's store).

`table` counts the lines per direction and again by `provider_right`. Each comparison keeps to the lines
that have both sides (`_where_plain`, `_where_alone`, `_where_saved`). `no_reasoning_added` counts reviewed
requests in which the receiver closed its thinking within 12 tokens after the cue. Seconds to the answer are
provider seconds to the cut plus the receiver's request, against the receiver alone.
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import careful_run as cr
import gate_branch as gb
import gate_report as rep

gr, cal, rs, study = cr.gr, cr.cal, cr.rs, cr.study
other = cr.other
AIME, MMLU = cr.AIME, cr.MMLU
LIMIT = 'receiver:full_thinking_limit'
SIDES = ('plain', 'alone', 'saved')
COUNTS = ('experiments', 'prefixes', 'reviewed_right', 'reviewed_hit_the_limit', 'no_reasoning_added') + tuple(
    name for side in SIDES for name in ('with_'+side, side+'_right', 'reviewed_right_where_'+side,
                                        side+'_right_reviewed_wrong', side+'_wrong_reviewed_right'))


def stores(folder, name):
    """The reviewed records of both receivers; the folder has to be one that the plan of this cue can read."""
    return {m: cr.records(folder, m, name) for m in study.MODEL_KEYS}


def part(row):
    return None if row is None else dict(correct=bool(row['correct']), seconds=row['seconds'],
                                         tokens=row['output_tokens'])


def lines(reviewed, main, dataset, cells, baseline, name):
    """One line per cell whose reviewed record is generated; the rest is counted in `left`."""
    out, left = [], Counter()
    for c in cells:
        text = cal.prefix_of(c)
        if not text:
            left['no_prefix'] += 1
            continue
        provider, receiver, item_id = c['provider'], other(c['provider']), c['item']['id']
        sha = rs.sha_text(text)
        row = reviewed[receiver].read(cr.key_of(name, dataset, item_id, receiver, sha))
        if row is None:
            left['not_generated_yet'] += 1
            continue
        alone = main[receiver].read('alone', gr.keys_of(dataset, item_id, receiver)['alone'])
        plain = main[receiver].read('continued', gr.keys_of(dataset, item_id, receiver, sha)['continued'])
        old = baseline.get((item_id, provider, c['method'], int(c['level'])))
        saved = right = None
        if old is not None:
            saved = gb.branches(dict(c, previous_screened_correct=c.get('previous_screened_correct',
                                                                        old.get('correct') == 'True')), old)['keep']
            right = old['provider_solo_full_correct'] == 'True'
        else:
            solo = main[provider].read('alone', gr.keys_of(dataset, item_id, provider)['alone'])
            right = None if solo is None else bool(solo['correct'])
        point = c['screened_point'] if c['action'] == 'cut' else c['point']
        out.append(dict(
            direction=provider+'->'+receiver, item=item_id, cell=c['method']+':'+str(c['level']), prefix=sha,
            received=row['received'], screening=c['action'], provider_right=right,
            donor_seconds=point['cost']['seconds'], reviewed=part(row), plain=part(plain), alone=part(alone),
            saved=saved, limit=LIMIT in (row['flags'] or []), added_tokens=row['trace_tokens'],
            predicted=row['predicted'], gold=row['gold']))
    return out, dict(left)


def count(made):
    """Counts and means of one group of lines."""
    t = Counter(dict.fromkeys(COUNTS, 0))
    seconds, tokens = Counter(), Counter()
    t['experiments'], t['prefixes'] = len(made), len({l['prefix'] for l in made})
    for l in made:
        mine = l['reviewed']
        t['reviewed_right'] += mine['correct']
        t['reviewed_hit_the_limit'] += bool(l['limit'])
        t['no_reasoning_added'] += l['added_tokens'] <= 12
        seconds['reviewed'] += l['donor_seconds'] + mine['seconds']
        tokens['reviewed'] += mine['tokens']
        for side in SIDES:
            theirs = l[side]
            if theirs is None:
                continue
            t['with_'+side] += 1
            t[side+'_right'] += bool(theirs['correct'])
            t['reviewed_right_where_'+side] += mine['correct']
            t[side+'_right_reviewed_wrong'] += bool(theirs['correct']) and not mine['correct']
            t[side+'_wrong_reviewed_right'] += mine['correct'] and not theirs['correct']
            seconds[side] += theirs['seconds'] + (0.0 if side == 'alone' else l['donor_seconds'])
            tokens[side] += theirs['tokens']
    n = dict(reviewed=len(made), **{side: t['with_'+side] for side in SIDES})
    return dict(t, mean_seconds_to_answer={k: v/n[k] for k, v in seconds.items() if n[k]},
                mean_receiver_tokens={k: v/n[k] for k, v in tokens.items() if n[k]})


def group_of(line):
    right = line['provider_right']
    return 'provider_' + ('unknown' if right is None else 'right' if right else 'wrong')


def table(made):
    """Per direction: every line (`all`) and the lines of each `provider_right` group."""
    out = {}
    for direction in sorted({l['direction'] for l in made}):
        mine = [l for l in made if l['direction'] == direction]
        out[direction] = dict(all=count(mine), **{g: count([l for l in mine if group_of(l) == g])
                                                  for g in sorted({group_of(l) for l in mine})})
    return out


def progress(reviewed, main, dataset, cells, name):
    """How much of one dataset is generated, per receiver."""
    out = {}
    for receiver in study.MODEL_KEYS:
        grouped = gr.by_item(cells, receiver)
        reqs = [(i, r) for i, (_, found) in grouped.items() for r in found]
        t = Counter(items=len(grouped), prefixes=len(reqs))
        t['alone'] = sum(main[receiver].read('alone', gr.keys_of(dataset, i, receiver)['alone']) is not None
                         for i in grouped)
        t['reviewed'] = sum(reviewed[receiver].read(cr.key_of(name, dataset, i, receiver, r['key'][1])) is not None
                            for i, r in reqs)
        out[receiver] = dict(t)
    return out


def look(reviewed, main, dataset, cells, receiver, item_id, name, width=240):
    """One item as this receiver saw it: the solo run, and per received prefix the reviewed and the plain request."""
    def short(row):
        return None if row is None else dict(
            sent=row['sent'], correct=row['correct'], predicted=row['predicted'], gold=row['gold'],
            output_tokens=row['output_tokens'], seconds=round(row['seconds'], 1), termination=row['termination'],
            flags=row['flags'], starts=row['text'][:width], ends=row['text'][-width:])
    out = dict(item=item_id, receiver=receiver, cue=name, prefixes=[],
               alone=short(main[receiver].read('alone', gr.keys_of(dataset, item_id, receiver)['alone'])))
    for r in gr.by_item(cells, receiver)[item_id][1]:
        sha = r['key'][1]
        out['prefixes'].append(dict(
            cells=r['cells'], screening=r['cell']['action'], received=r['seam'], prefix_tokens=r['prefix_tokens'],
            prefix_ends=r['text'][-width:],
            reviewed=short(reviewed[receiver].read(cr.key_of(name, dataset, item_id, receiver, sha))),
            plain=short(main[receiver].read('continued', gr.keys_of(dataset, item_id, receiver, sha)['continued']))))
    return out


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['progress', 'table', 'lines', 'look'])
    parser.add_argument('--cue', choices=sorted(cr.CUES), default='user')
    parser.add_argument('--dataset', choices=[AIME, MMLU], default=AIME)
    parser.add_argument('--store', default=None, help='folder of the reviewed records, under review-1213/')
    parser.add_argument('--main', default=gr.STORE.name, help="folder of gate_run.py's records")
    parser.add_argument('--receiver', choices=study.MODEL_KEYS)
    parser.add_argument('--item', type=int)
    args = parser.parse_args()
    mine = stores(HERE/args.store if args.store else cr.folder_of(args.cue), args.cue)
    theirs = rep.stores(HERE/args.main)
    _, planned = gr.cells_of(args.dataset)
    if args.action == 'progress':
        print(json.dumps(progress(mine, theirs, args.dataset, planned, args.cue), ensure_ascii=False, indent=1))
    elif args.action == 'look':
        cr.require(args.receiver is not None and args.item is not None, 'name --receiver and --item')
        print(json.dumps(look(mine, theirs, args.dataset, planned, args.receiver,
                              gr.ITEM_ID[args.dataset] % args.item, args.cue), ensure_ascii=False, indent=1))
    else:
        got, missing = lines(mine, theirs, args.dataset, planned, rs.baseline_rows(), args.cue)
        if args.action == 'table':
            print(json.dumps(dict(dataset=args.dataset, cue=args.cue, left_out=missing, directions=table(got)),
                             ensure_ascii=False, indent=1))
        else:
            for one in got:
                print(json.dumps(one, ensure_ascii=False))
