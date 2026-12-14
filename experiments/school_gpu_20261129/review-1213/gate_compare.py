"""Each experiment of the gate_run.py run beside the saved run of the same experiment (reads records, no model).

    python gate_compare.py table [--dataset aime2025|mmlupro] [--store run]
    python gate_compare.py lines [--dataset aime2025|mmlupro] [--store run]

One line per experiment (an item at one handoff point in one direction) whose solo run and continuation are
generated in this run:

  saved   what the saved run gave for the same received reasoning. For a reasoning cut partway this is the
          old seam (a line break after the cut); for a whole reasoning it is the request this run repeats.
  now     the continuation of this run (gate_run.py: `direct` at the cut, `newline` after a whole reasoning).
  alone   the receiver from the problem statement, in this run.
  provider_right   whether the provider's own full solo run, the run the received reasoning was cut from,
          ended on the right answer. The saved row says so; where no row is saved (the MMLU-Pro items past
          the 51 that were run) the provider's solo record of this run does.

`table` counts the lines per direction, and again within each group: by `provider_right`, by the seam, by
the screening action. A line without a saved row counts in `now` and `alone` and not in `saved`; the
`_where_saved` counts keep to the lines that have one, so that `saved` is compared with the same lines.
Seconds to the answer are provider seconds to the cut plus the continuation, against the receiver alone.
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
import gate_report as rep
import gate_run as gr

cal, rs, study = gp.cal, gp.rs, gp.study
other = gp.other
AIME, MMLU = gp.AIME, gp.MMLU
LIMIT = 'receiver:full_thinking_limit'
COUNTS = ('experiments', 'prefixes', 'now_right', 'alone_right', 'now_wrong_alone_right', 'now_right_alone_wrong',
          'now_hit_the_limit', 'with_saved_row', 'saved_right', 'now_right_where_saved', 'alone_right_where_saved',
          'saved_right_now_wrong', 'saved_wrong_now_right')


def part(row):
    return dict(correct=bool(row['correct']), seconds=row['seconds'], tokens=row['output_tokens'])


def lines(files, dataset, cells, baseline):
    """One line per cell whose solo run and continuation are generated; the rest is counted in `left`."""
    out, left = [], Counter()
    for c in cells:
        text = cal.prefix_of(c)
        if not text:
            left['no_prefix'] += 1
            continue
        provider, receiver, item_id = c['provider'], other(c['provider']), c['item']['id']
        alone = files[receiver].read('alone', gr.keys_of(dataset, item_id, receiver)['alone'])
        continued = files[receiver].read('continued',
                                         gr.keys_of(dataset, item_id, receiver, rs.sha_text(text))['continued'])
        if alone is None or continued is None:
            left['not_generated_yet'] += 1
            continue
        old = baseline.get((item_id, provider, c['method'], int(c['level'])))
        saved = right = None
        if old is not None:
            # an AIME cell carries what its 정답 노출 전 continuation gave; an MMLU-Pro cell reads it from the saved row
            saved = gb.branches(dict(c, previous_screened_correct=c.get('previous_screened_correct',
                                                                        old.get('correct') == 'True')), old)['keep']
            right = old['provider_solo_full_correct'] == 'True'
        else:
            solo = files[provider].read('alone', gr.keys_of(dataset, item_id, provider)['alone'])
            right = None if solo is None else bool(solo['correct'])
        point = c['screened_point'] if c['action'] == 'cut' else c['point']
        out.append(dict(
            direction=provider+'->'+receiver, item=item_id, cell=c['method']+':'+str(c['level']),
            prefix=continued['prefix_sha'], seam=continued['seam'], screening=c['action'], provider_right=right,
            donor_seconds=point['cost']['seconds'], saved=saved, now=part(continued), alone=part(alone),
            limit=LIMIT in continued['flags'], predicted=continued['predicted'], gold=continued['gold']))
    return out, dict(left)


def count(made):
    """Counts and means of one group of lines."""
    t = Counter(dict.fromkeys(COUNTS, 0))
    seconds, tokens = Counter(), Counter()
    t['experiments'], t['prefixes'] = len(made), len({l['prefix'] for l in made})
    for l in made:
        now, alone, saved = l['now'], l['alone'], l['saved']
        t['now_right'] += now['correct']
        t['alone_right'] += alone['correct']
        t['now_wrong_alone_right'] += alone['correct'] and not now['correct']
        t['now_right_alone_wrong'] += now['correct'] and not alone['correct']
        t['now_hit_the_limit'] += bool(l['limit'])
        seconds['now'] += l['donor_seconds'] + now['seconds']
        seconds['alone'] += alone['seconds']
        tokens['now'] += now['tokens']
        tokens['alone'] += alone['tokens']
        if saved is None:
            continue
        t['with_saved_row'] += 1
        t['saved_right'] += bool(saved['correct'])
        t['now_right_where_saved'] += now['correct']
        t['alone_right_where_saved'] += alone['correct']
        t['saved_right_now_wrong'] += bool(saved['correct']) and not now['correct']
        t['saved_wrong_now_right'] += now['correct'] and not saved['correct']
        seconds['saved'] += l['donor_seconds'] + saved['seconds']
        tokens['saved'] += saved['tokens']
    n = dict(now=len(made), alone=len(made), saved=t['with_saved_row'])
    return dict(t, mean_seconds_to_answer={k: v/n[k] for k, v in seconds.items() if n[k]},
                mean_receiver_tokens={k: v/n[k] for k, v in tokens.items() if n[k]})


def group_of(line):
    right = line['provider_right']
    return ('provider_'+('unknown' if right is None else 'right' if right else 'wrong'), 'seam_'+line['seam'],
            'screening_'+line['screening'])


def table(made):
    """Per direction: every line (`all`) and each group of `group_of`."""
    out = {}
    for direction in sorted({l['direction'] for l in made}):
        mine = [l for l in made if l['direction'] == direction]
        names = sorted({g for l in mine for g in group_of(l)})
        out[direction] = dict(all=count(mine), **{g: count([l for l in mine if g in group_of(l)]) for g in names})
    return out


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['table', 'lines'])
    parser.add_argument('--dataset', choices=[AIME, MMLU], default=AIME)
    parser.add_argument('--store', default=gr.STORE.name)
    args = parser.parse_args()
    _, planned = gr.cells_of(args.dataset)
    got, missing = lines(rep.stores(HERE/args.store), args.dataset, planned, rs.baseline_rows())
    if args.action == 'table':
        print(json.dumps(dict(dataset=args.dataset, left_out=missing, directions=table(got)), ensure_ascii=False,
                         indent=1))
    else:
        for one in got:
            print(json.dumps(one, ensure_ascii=False))
