"""Which review prompt goes into the full run: the two rules, applied to saved outcome rows of the calibration.

Both rules were fixed before the rows they are applied to were read. No model is loaded here.

  guard NAME            exit 0 when NAME lost no more right_track answers than the plain continuation loses
                        with another seed (`plain_s18`), on the same prefixes; exit 1 otherwise.
  choose NEW CURRENT    prints NEW when NEW has at least MARGIN more right answers than CURRENT on the
                        repairable prefixes that both have run, and CURRENT otherwise.

MARGIN is 2: the plain continuation, its second seed, review_v3, `external` and `first` were right on 1 or 2 of
the 10 repairable prefixes each, and not on the same ones, so one more right answer is within what chance gives.
"""
import argparse
import json
import sys
from pathlib import Path

STORE = Path(__file__).resolve().parent/'calibration-1211'
MARGIN = 2


def rows(name, group):
    """(receiver, prefix) -> correct, for the outcome rows of one candidate in one group."""
    path = STORE/('outcome-'+name+'.json')
    if not path.exists():
        return {}
    return {(r['receiver'], r['prefix_sha']): bool(r['correct'])
            for r in json.loads(path.read_text(encoding='utf-8'))['rows'] if r['group'] == group}


def guard(name, reference='plain_s18'):
    """(passes, right answers of NAME, right answers of the reference, number of prefixes)."""
    ref, got = rows(reference, 'right_track'), rows(name, 'right_track')
    if not ref or set(got) != set(ref):
        raise RuntimeError('right_track rows of %s do not cover the prefixes of %s' % (name, reference))
    return sum(got.values()) >= sum(ref.values()), sum(got.values()), sum(ref.values()), len(ref)


def choose(new, current, margin=MARGIN):
    """(chosen name, right answers of NEW, right answers of CURRENT, number of prefixes both have run)."""
    a, b = rows(new, 'repairable'), rows(current, 'repairable')
    both = sorted(set(a) & set(b))
    if not both:
        raise RuntimeError('no repairable prefix was run by both %s and %s' % (new, current))
    right_new, right_current = sum(a[k] for k in both), sum(b[k] for k in both)
    return (new if right_new >= right_current + margin else current), right_new, right_current, len(both)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['guard', 'choose'])
    parser.add_argument('names', nargs='+')
    args = parser.parse_args()
    if args.action == 'guard':
        ok, right, right_ref, n = guard(args.names[0])
        print('guard %s: right_track %d of %d, plain_s18 %d: %s' % (args.names[0], right, n, right_ref,
                                                                    'pass' if ok else 'fail'), flush=True)
        sys.exit(0 if ok else 1)
    chosen, right_new, right_current, n = choose(args.names[0], args.names[1])
    print('choose: %s %d, %s %d, on %d repairable prefixes' % (args.names[0], right_new, args.names[1],
                                                               right_current, n), file=sys.stderr, flush=True)
    print(chosen, flush=True)
