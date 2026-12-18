"""How each handoff of the 12/13 to 12/15 runs went, item by item (records only: CPU, no model).

    python handoff_audit.py lines [--datasets aime2025 mmlupro] [--main run] [--careful careful-user]
    python handoff_audit.py summary --lines FILE

`lines` prints one JSON line per experiment (an item at one handoff point in one direction):

  what was handed over
    whole           the provider's whole reasoning (it closed its thinking there) or a part of it
    prefix_tokens   length of the received reasoning
    prefix_states   the answer the received reasoning already states near its end (regex on its last
                    1,500 characters; None when it states none)
    trace           the provider's own full solo run, the run the offline cuts come from: its answer and
                    whether it is right. An online cut is a budgeted run of the same request and seed;
                    `same_trace` tells whether its text is the start of that full run.
  what the receiver did
    kind            continued (gate_run.py's plain continuation, 4B receiver only) or reviewed
                    (careful_run.py's review with the cue of the provider, both receivers)
    receiver        what the receiver of that kind wrote:
                    predicted, correct, thinking tokens, seconds, whether it ran to the context limit, how
                    often it writes a doubt word (mistake, error, wrong, ...) and whether it says it starts
                    over (start over, from scratch, solve ... again, ...).
    follows_trace   the receiver's answer is the answer of the provider's full run
    alone           the receiver from the problem statement (gate_run.py's alone record)

`summary` reads such a file and prints, per dataset, direction and kind: the four cases of
(provider's full run right or wrong) x (receiver kept its answer or not), the gains and losses against the
receiver alone, the result per handoff point (out of 30 or 70), and the overlap of the two models' solo
errors per item.
"""
import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import careful_run as cr
import gate_run as gr

base, cal, rs, study = gr.base, gr.cal, gr.rs, gr.study
other = gr.other
AIME, MMLU = gr.AIME, gr.MMLU
LIMIT = 'receiver:full_thinking_limit'
TAIL = 1500

STATES = {
    AIME: [r'\\boxed\{\s*(\d+)\s*\}', r'answer is[:\s]*\$*\\?\(?\s*\**(\d+)',
           r'answer (?:should|would|must) be[:\s]*\$*\s*(\d+)', r'final answer[:\s]*\$*\s*(\d+)'],
    MMLU: [r'answer is[:\s]*\(?\**([A-J])\b', r'answer (?:should|would|must) be[:\s]*(?:option\s*)?\(?([A-J])\b',
           r'(?:option|choice)\s*\(?([A-J])\)?\s*(?:is|would be|seems)\s*(?:the\s*)?(?:correct|right|best|answer)',
           r'<answer>\s*([A-J])\s*</answer>'],
}
DOUBT = re.compile(r'\b(mistake|error|wrong|incorrect|miscalculat\w*|contradict\w*|flaw\w*)\b', re.I)
RESTART = re.compile(r'(start over|starting over|from scratch|start again|from the beginning|solve (?:it|this|the '
                     r'problem) again|re-?solve|redo the (?:whole|entire)|approach (?:it|this) (?:again|differently))',
                     re.I)


def stated(dataset, text):
    """The last answer the text states near its end; None when it states none."""
    tail, found = text[-TAIL:], []
    for pattern in STATES[dataset]:
        found += [(m.start(), m.group(1)) for m in re.finditer(pattern, tail, re.I)]
    if not found:
        return None
    value = max(found)[1]
    return str(int(value)) if dataset == AIME else value.upper()


def same(dataset, a, b):
    if a is None or b is None:
        return False
    if dataset == AIME:
        try:
            return int(str(a).strip()) == int(str(b).strip())
        except ValueError:
            return str(a).strip() == str(b).strip()
    return str(a).strip().upper() == str(b).strip().upper()


def behaviour(row):
    text = row.get('text') or ''
    doubts = [m.start() for m in DOUBT.finditer(text)]
    return dict(doubt_words=len(doubts), first_doubt_at=round(doubts[0]/len(text), 3) if doubts else None,
                says_restart=bool(RESTART.search(text)))


def part(row, dataset=None, full=False):
    if row is None:
        return None
    out = dict(predicted=row['predicted'], correct=bool(row['correct']), tokens=row['output_tokens'],
               thinking=row['trace_tokens'], seconds=round(row['seconds'], 1),
               limit=LIMIT in (row['flags'] or []), closed=row['termination'] == 'natural')
    return dict(out, **behaviour(row)) if full else out


def trace_of(saved, cell):
    """The provider's own full solo run (offline source) of this item: answer, right or wrong, its text."""
    src = saved.store.read('sources', study.source_key('offline', cell['item'], cell['provider'], 'full'))
    if src is None:
        return None, ''
    ev = src.get('solo_evaluation') or {}
    whole = ((src.get('cuts') or {}).get('100') or {}).get('text') or ''
    return dict(predicted=ev.get('answer'), correct=bool(src.get('status') == 'completed' and ev.get('correct'))), whole


def lines(saved, main, reviewed, dataset, cells):
    """`reviewed`: receiver -> careful_run.py's store of that receiver. The 8B receiver gives one line per
    experiment (its review); the 4B receiver gives one for its plain continuation and one for its review."""
    out, left = [], Counter()
    for c in cells:
        text = cal.prefix_of(c)
        if not text:
            left['no_prefix'] += 1
            continue
        provider, receiver, item_id = c['provider'], other(c['provider']), c['item']['id']
        sha = rs.sha_text(text)
        plain = main[receiver].read('continued', gr.keys_of(dataset, item_id, receiver, sha)['continued'])
        mine = reviewed.get(receiver)
        kinds = [('reviewed', None if mine is None else mine.read(cr.key_of('user', dataset, item_id, receiver, sha)))]
        if receiver == 'qwen3_4b':
            kinds.insert(0, ('continued', plain))
        alone = main[receiver].read('alone', gr.keys_of(dataset, item_id, receiver)['alone'])
        provider_alone = main[provider].read('alone', gr.keys_of(dataset, item_id, provider)['alone'])
        trace, whole_text = trace_of(saved, c)
        point = c['screened_point'] if c['action'] == 'cut' else c['point']
        for kind, row in kinds:
            if row is None:
                left['not_generated ' + receiver + ' ' + kind] += 1
                continue
            got = part(row, dataset, full=True)
            out.append(dict(
                dataset=dataset, direction=provider + '->' + receiver, item=int(item_id.rsplit('/', 1)[1]),
                cell=c['method'] + ':' + str(c['level']), kind=kind, whole=gr.whole(c), screening=c['action'],
                received=row.get('received') or row.get('seam'), prefix_tokens=point.get('n'),
                donor_seconds=round(point['cost']['seconds'], 1), prefix_states=stated(dataset, text),
                same_trace=whole_text.startswith(text) if whole_text else None, trace=trace,
                receiver=got, plain=part(plain) if kind == 'reviewed' else None, alone=part(alone),
                provider_alone=part(provider_alone),
                follows_trace=same(dataset, got['predicted'], (trace or {}).get('predicted')),
                follows_prefix=same(dataset, got['predicted'], stated(dataset, text)), gold=row['gold']))
    return out, dict(left)


def case_of(line):
    t = line['trace']
    right = None if t is None else t['correct']
    kept = line['follows_trace']
    if right is None:
        return 'trace_unknown'
    if right:
        return 'trace_right_kept' if kept else ('trace_right_changed_right' if line['receiver']['correct']
                                                 else 'trace_right_changed_wrong')
    if kept:
        return 'trace_wrong_kept_wrong'
    return 'trace_wrong_changed_right' if line['receiver']['correct'] else 'trace_wrong_changed_wrong'


def summary(made):
    out = {}
    for (dataset, direction, kind) in sorted({(l['dataset'], l['direction'], l['kind']) for l in made}):
        mine = [l for l in made if (l['dataset'], l['direction'], l['kind']) == (dataset, direction, kind)]
        cases = Counter(case_of(l) for l in mine)
        gain_loss = Counter()
        behaviour_by = defaultdict(Counter)
        for l in mine:
            a = l['alone']
            group = 'trace_' + ('unknown' if l['trace'] is None else 'right' if l['trace']['correct'] else 'wrong')
            b = behaviour_by[group]
            b['n'] += 1
            b['doubt_any'] += l['receiver']['doubt_words'] > 0
            b['says_restart'] += l['receiver']['says_restart']
            b['right'] += l['receiver']['correct']
            b['kept'] += l['follows_trace']
            b['limit'] += l['receiver']['limit']
            if l['prefix_states'] is not None:
                b['prefix_states'] += 1
                b['kept_prefix_answer'] += l['follows_prefix']
            if a is None:
                continue
            h = l['receiver']['correct']
            gain_loss[group + (' gain' if h and not a['correct'] else ' loss' if a['correct'] and not h
                               else ' both_right' if h else ' both_wrong')] += 1
        points = defaultdict(Counter)
        for l in mine:
            p = points[l['cell']]
            p['n'] += 1
            p['handoff_right'] += l['receiver']['correct']
            p['alone_right'] += bool(l['alone'] and l['alone']['correct'])
            p['trace_right'] += bool(l['trace'] and l['trace']['correct'])
            p['whole'] += l['whole']
            p['prefix_states'] += l['prefix_states'] is not None
            p['kept'] += l['follows_trace']
            p['tokens'] += l['receiver']['tokens']
            p['seconds'] += l['donor_seconds'] + l['receiver']['seconds']
        out[dataset + ' ' + direction + ' ' + kind] = dict(
            experiments=len(mine), cases=dict(cases), against_alone=dict(gain_loss),
            behaviour={k: dict(v) for k, v in behaviour_by.items()},
            points={k: dict(v, tokens=round(v['tokens']/v['n']), seconds=round(v['seconds']/v['n'], 1))
                    for k, v in sorted(points.items())},
            same_trace=dict(Counter(str(l['same_trace']) for l in mine)))
    return out


def overlap(made):
    """Per dataset: items both models solve alone, only one of them, or neither (gate_run.py's alone records)."""
    solo = defaultdict(dict)
    for l in made:
        receiver = l['direction'].split('->')[1]
        if l['alone'] is not None:
            solo[(l['dataset'], l['item'])][receiver] = l['alone']['correct']
        if l['provider_alone'] is not None:
            solo[(l['dataset'], l['item'])][l['direction'].split('->')[0]] = l['provider_alone']['correct']
    out = defaultdict(Counter)
    for (dataset, _), v in solo.items():
        if len(v) < 2:
            out[dataset]['missing'] += 1
            continue
        out[dataset][{(True, True): 'both', (True, False): 'only_4b', (False, True): 'only_8b',
                      (False, False): 'neither'}[(v['qwen3_4b'], v['qwen3_8b'])]] += 1
    return {k: dict(v) for k, v in out.items()}


def read_lines(path):
    with open(path, encoding='utf-8') as f:
        return [json.loads(x) for x in f if x.startswith('{"dataset"')]


def main(datasets, main_store, careful_store):
    data, cfg, _, original = base.setup()
    saved = study.Study(base.HERE, base.ARCHIVE, data, cfg, original, (), {})
    main_ = {m: gr.records(HERE/main_store, m) for m in study.MODEL_KEYS}
    reviewed = {m: cr.records(HERE/careful_store, m, 'user') for m in study.MODEL_KEYS}
    for d in datasets:
        _, cells = gr.cells_of(d)
        got, left = lines(saved, main_, reviewed, d, cells)
        for one in got:
            print(json.dumps(one, ensure_ascii=False))
        print(json.dumps(dict(left_out=left, dataset=d), ensure_ascii=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['lines', 'summary'])
    parser.add_argument('--datasets', nargs='+', choices=[AIME, MMLU], default=[AIME, MMLU])
    parser.add_argument('--main', default=gr.STORE.name)
    parser.add_argument('--careful', default=cr.folder_of('user').name)
    parser.add_argument('--lines')
    args = parser.parse_args()
    if args.action == 'lines':
        main(args.datasets, args.main, args.careful)
    else:
        made = read_lines(args.lines)
        print(json.dumps(dict(directions=summary(made), solo_overlap=overlap(made)), ensure_ascii=False, indent=1))
