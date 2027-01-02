"""Tables of followup_more.py's questions, made without a model and without anyone at the keyboard (1/3).

Reads the records only and writes report.md (Korean, for people), report.json and items.csv (one row per request,
no question text) to <store>-report/. It can be run at any time: what is missing is counted in the report.

    python -u review-1213/followup_more_report.py [followup-more-1227]

How an answer is counted. `strict` is the score of the pinned protocol. Some receivers ended the message inside the
open thinking, so that no answer was asked for; `right` takes for those the answer of close_followup.py (the folder
<store>-close/), and while that is missing, the '<answer>' that ends the thinking. Both are in every table.
Cost is the listed price of the tokens read and written (USD per 1,000 questions). The provider's seconds and
tokens up to the step are included. Intervals: 95%, questions drawn with replacement, every step of a question kept
together.
"""
import csv
import gzip
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
MODELS = ('qwen3_4b', 'qwen3_8b')
PRICE = {'qwen3_4b': (.03, .03), 'qwen3_8b': (.035, .138)}  # USD per million tokens read, written
ROLES = ('alone', 'direct', 'provider', 'reviewed', 'immediate', 'continued', 'probe', 'closed')
ANSWER = re.compile(r'<answer>\s*(.*?)\s*</answer>\s*(?:<\|im_end\|>)?\s*$', re.S)
NAMES = {'alone': '혼자 풀기', 'provider': '혼자 10단계로 풀기', 'direct': '생각 없이 바로 답하기'}
STRICT, RIGHT, SECONDS, USD = range(4)
DRAWS = 4000


def short(model):
    return model[-2:].upper()


def load(home):
    """{(model, role): [record]}; the closed answers come from the folder next to the store."""
    out = defaultdict(list)
    for m in MODELS:
        for role in ROLES:
            root = home.with_name(home.name + '-close') if role == 'closed' else home
            for path in sorted((root/m/role).glob('*.json.gz')):
                with gzip.open(path, 'rt', encoding='utf8') as f:
                    out[m, role].append(json.load(f))
    return out


def norm(value):
    text = str(value).strip().upper()
    return str(int(text)) if text.isdigit() else text


def usd(model, read, written):
    return (PRICE[model][0] * read + PRICE[model][1] * written) / 1000


def outcome(rec, model, closed, seconds=0.0, cost=0.0):
    """(strict, right, seconds, usd) of one request; `seconds` and `cost` are the provider's share."""
    strict = bool(rec['correct'])
    seconds, cost = seconds + rec['seconds'], cost + usd(model, rec['input_tokens'], rec['output_tokens'])
    done = closed.get(rec.get('record_digest'))
    if done is not None:  # the answer tokens that were still to come; the text before them was paid for already
        return strict, bool(done['correct']), seconds + done['seconds'], cost + usd(model, 0, done['output_tokens'])
    found = ANSWER.search(rec.get('text') or '') if rec.get('predicted') is None else None
    answer = found.group(1) if found else rec.get('predicted')  # a given answer counts even where the protocol fails it
    right = answer is not None and norm(answer) == norm(rec['gold'])
    return strict, right, seconds, cost


def mean(values):
    values = list(values)
    return sum(values) / len(values)


def draws(n):
    rng = random.Random(0)
    for _ in range(DRAWS):
        yield [rng.randrange(n) for _ in range(n)]


def points(new, old):
    """Mean difference in points with its interval; one value per question."""
    d = [x - y for x, y in zip(new, old)]
    b = sorted(mean(d[i] for i in pick) for pick in draws(len(d)))
    return [round(100 * v, 1) for v in (mean(d), b[int(.025 * DRAWS)], b[int(.975 * DRAWS)])]


def percent(new, old):
    """Ratio of the means minus one, in percent, with its interval."""
    f = lambda pick: 100 * (sum(new[i] for i in pick) / sum(old[i] for i in pick) - 1)
    b = sorted(f(pick) for pick in draws(len(new)))
    return [round(v) for v in (f(range(len(new))), b[int(.025 * DRAWS)], b[int(.975 * DRAWS)])]


def tables(records):
    """Everything the report prints, by dataset, and the rows of items.csv."""
    closed = {r['completes']: r for m in MODELS for r in records[m, 'closed']}
    single, hand, exposed, rows, unsent = defaultdict(dict), defaultdict(dict), {}, [], Counter()
    source = {(m, role, r['item']): r for m in MODELS for role in ('alone', 'provider') for r in records[m, role]}

    def row(r, provider, receiver, arm, place, v):
        rows.append([r['dataset'], r['item'].split('/')[-1], provider and short(provider), short(receiver), arm, place,
                     int(v[STRICT]), int(v[RIGHT]), f'{v[SECONDS]:.1f}', f'{v[USD]:.4f}',
                     int(bool(r.get('gold_selection'))) if provider else ''])
    for m in MODELS:
        for role in NAMES:
            for r in records[m, role]:
                if not r.get('sent', True):
                    unsent[r['dataset'] + ' ' + role] += 1
                    continue
                single[r['dataset'], m, role][r['item']] = v = outcome(r, m, closed)
                row(r, '', m, role, '', v)
        for role in ('reviewed', 'immediate', 'continued'):
            for r in records[m, role]:
                p, step = r['provider'], r.get('step')
                src = source.get((p, 'alone' if step is None else 'provider', r['item']))
                if not r.get('sent', True) or src is None:
                    unsent[r['dataset'] + ' ' + role] += 1
                    continue
                v = outcome(r, m, closed, r['provider_seconds'], usd(p, src['input_tokens'], r['prefix_tokens']))
                for place in [step] if step is not None else r['cells']:
                    hand[r['dataset'], p, m, role, place][r['item']] = v
                    exposed[r['dataset'], p, m, role, place, r['item']] = bool(r.get('gold_selection'))
                    row(r, p, m, role, place, v)
    return single, hand, exposed, sorted(rows, key=str), dict(unsent), closed


def line(values):
    v = list(values)
    return dict(n=len(v), strict=sum(x[STRICT] for x in v), right=sum(x[RIGHT] for x in v),
                seconds=round(mean(x[SECONDS] for x in v), 1), usd=round(mean(x[USD] for x in v), 4))


def against(hand, d, p, m, role, other):
    """The handoff, averaged over the steps of each question, against `other`: {item: outcome} or {step: {...}}."""
    mine, theirs = defaultdict(list), defaultdict(list)
    for (dd, pp, mm, rr, place), values in hand.items():
        if (dd, pp, mm, rr) != (d, p, m, role) or not isinstance(place, int):
            continue
        base = other.get(place, {}) if other and isinstance(next(iter(other)), int) else other
        for item in values.keys() & base.keys():
            mine[item].append(values[item])
            theirs[item].append(base[item])
    if not mine:
        return None
    ids = sorted(mine)
    col = lambda rows, k: [mean(x[k] for x in rows[i]) for i in ids]
    return dict(questions=len(ids), strict=points(col(mine, STRICT), col(theirs, STRICT)),
                right=points(col(mine, RIGHT), col(theirs, RIGHT)),
                seconds=percent(col(mine, SECONDS), col(theirs, SECONDS)), usd=percent(col(mine, USD), col(theirs, USD)))


def cheaper(hand, single, d, p, m, step):
    """The handoff at one step and the most accurate method that costs the same or less, on shared questions."""
    mine = hand.get((d, p, m, 'reviewed', step))
    if not mine:
        return None
    methods = {f'{short(x)} {NAMES[role]}': v for (dd, x, role), v in single.items() if dd == d}
    methods.update({f'{short(x)} {s}단계까지 생각하고 바로 답하기': v for (dd, x, y, role, s), v in hand.items()
                    if dd == d and x == y and role == 'immediate' and isinstance(s, int)})
    # a method still missing many questions would shrink the comparison, so it is left out until it is complete
    methods = {n: v for n, v in methods.items() if len(mine.keys() & v.keys()) >= .95 * len(mine)}
    shared = set(mine).intersection(*methods.values())
    if not methods or not shared:
        return None
    of = lambda v, k: mean(v[i][k] for i in shared)
    allowed = {n: v for n, v in methods.items() if of(v, USD) <= of(mine, USD)}
    out = dict(step=step, n=len(shared), right=sum(mine[i][RIGHT] for i in shared), usd=round(of(mine, USD), 4),
               compared=len(methods))
    if allowed:
        best = max(allowed, key=lambda n: (of(allowed[n], RIGHT), -of(allowed[n], USD)))
        v = allowed[best]
        out.update(best=best, best_right=sum(v[i][RIGHT] for i in shared), best_usd=round(of(v, USD), 4),
                   only_handoff=sum(mine[i][RIGHT] and not v[i][RIGHT] for i in shared),
                   only_best=sum(v[i][RIGHT] and not mine[i][RIGHT] for i in shared))
    return out


def judge(records, closed, d, probe='think_path'):
    """The rule of gate_run.py (think_path, threshold 0): go on with the received text, or solve alone."""
    out = {}
    for m in MODELS:
        alone = {r['item']: outcome(r, m, closed) for r in records[m, 'alone'] if r['dataset'] == d}
        plain = {(r['item'], r['prefix_sha']): r for r in records[m, 'continued'] if r['dataset'] == d}
        items = defaultdict(list)
        for r in records[m, 'probe']:
            k = plain.get((r['item'], r['prefix_sha']))
            if r['dataset'] != d or r.get('gate') != probe or k is None or r['item'] not in alone:
                continue
            drop = r.get('doubt') is not None and r['doubt'] > 0
            keep, solo = outcome(k, m, closed, k['provider_seconds']), alone[r['item']]
            rule = solo[RIGHT] if drop else keep[RIGHT]
            took = k['provider_seconds'] + r['seconds'] + solo[SECONDS] if drop else keep[SECONDS] + r['seconds']
            items[r['item']] += [(rule, keep[RIGHT], solo[RIGHT], drop, took, keep[SECONDS], solo[SECONDS])] * len(r['cells'])
        if not items:
            continue
        every, col = [x for v in items.values() for x in v], lambda k: [mean(x[k] for x in v) for v in items.values()]
        out[m] = dict(questions=len(items), cells=len(every), rule=sum(x[0] for x in every), keep=sum(x[1] for x in every),
                      alone=sum(x[2] for x in every), discarded=sum(x[3] for x in every),
                      rule_vs_keep=points(col(0), col(1)), rule_vs_alone=points(col(0), col(2)),
                      seconds=dict(zip(('rule', 'keep', 'alone'), (round(mean(x[k] for x in every), 1) for k in (4, 5, 6)))))
    return out


def status(home, model):
    path = home/model/'status.json'
    return json.loads(path.read_text(encoding='utf8')).get('state') if path.exists() else 'missing'


def build(home):
    records = load(home)
    single, hand, exposed, rows, unsent, closed = tables(records)
    out = dict(store=home.name, state={m: status(home, m) for m in MODELS}, closed_answers=len(closed),
               still_open=sum(1 for m in MODELS for role in ('reviewed', 'continued') for r in records[m, role]
                              if r.get('status') == 'quality_failure' and r.get('termination') == 'incomplete'
                              and r['record_digest'] not in closed),
               unsent=unsent, datasets={})
    for d in sorted({k[0] for k in single}):
        part = out['datasets'][d] = dict(single={}, steps={}, against={}, cheaper={}, cuts={}, judge=judge(records, closed, d))
        for m in MODELS:
            for role in NAMES:
                if single.get((d, m, role)):
                    part['single'][f'{short(m)} {NAMES[role]}'] = line(single[d, m, role].values())
        for p in MODELS:
            for m in MODELS:
                name = f'{short(p)}>{short(m)}'
                for role in ('reviewed', 'immediate'):
                    places = {k[4]: v for k, v in hand.items() if k[:4] == (d, p, m, role)}
                    for place in sorted(places, key=str):
                        v = places[place]
                        hidden = [i for i in v if not exposed[d, p, m, role, place, i]]
                        row = dict(line(v.values()), not_exposed=len(hidden),
                                   not_exposed_right=sum(v[i][RIGHT] for i in hidden))
                        part['steps' if isinstance(place, int) else 'cuts'].setdefault(f'{name} {role}', {})[place] = row
                if p == m:
                    continue
                own = {s: hand.get((d, p, p, 'reviewed', s), {}) for s in range(1, 11)}
                others = {f'{short(p)}가 자기 풀이를 이어 풀기': own if any(own.values()) else {}}
                others.update({f'{short(x)} {NAMES[role]}': single.get((d, x, role), {}) for x in MODELS
                               for role in ('alone', 'provider')})
                part['against'][name] = {n: r for n, o in others.items()
                                         if o and (r := against(hand, d, p, m, 'reviewed', o)) is not None}
                part['cheaper'][name] = [r for s in range(1, 11) if (r := cheaper(hand, single, d, p, m, s))]
    return out, rows


def markdown(out):
    say = []
    table = lambda head, body: say.extend(['| ' + ' | '.join(head) + ' |', '|' + '---|' * len(head),
                                           *('| ' + ' | '.join(map(str, r)) + ' |' for r in body), ''])
    span = lambda v, unit: f'{v[0]:+g}{unit} [{v[1]:+g}, {v[2]:+g}]'
    say += [f"# {out['store']} 결과표", '', '자동으로 만든 표입니다. 해석은 들어 있지 않습니다.', '',
            '- 상태: ' + ', '.join(f'{short(m)} {s}' for m, s in out['state'].items())
            + ('' if set(out['state'].values()) == {'completed'} else '. **아직 다 끝나지 않았거나 실패한 요청이 있습니다.**'),
            f"- 생각을 닫지 않고 끝난 답변: 다시 받은 답 {out['closed_answers']}건, 아직 다시 받지 않은 것 {out['still_open']}건",
            '- 맞힘은 이 답변들까지 읽은 수이고, 엄격 채점은 정해 둔 채점 규칙 그대로의 수입니다.',
            '- 비용은 공개 API 가격으로 셈한 천 문제당 달러입니다. 넘겨준 모델이 쓴 시간과 비용도 들어 있습니다.',
            '- 대괄호는 95% 구간입니다. 0을 포함하면 차이가 있다고 말하기 어렵습니다.', '']
    if out['unsent']:
        say += [f"- 보내지 못했거나 짝이 없는 요청: {out['unsent']}", '']
    head = ['맞힘', '엄격 채점', '시간(초)', '비용($)']
    nums = lambda v: [f"{v['right']}/{v['n']}", v['strict'], v['seconds'], v['usd']]
    for d, part in out['datasets'].items():
        say += [f'## {d}', '', '### 한 모델이 혼자', '']
        table(['방식'] + head, [[n] + nums(v) for n, v in part['single'].items()])
        for name, steps in part['steps'].items():
            pair, role = name.split()
            p, m = pair.split('>')
            how = '생각하며 이어 풀기' if role == 'reviewed' else '바로 답하기'
            say += [f"### {p}의 10단계 풀이를 {m}가 받아 {how}" + (' (비교용: 같은 모델)' if p == m else ''), '']
            table(['단계'] + head + ['정답 표시가 없던 문항만'],
                  [[s] + nums(v) + [f"{v['not_exposed_right']}/{v['not_exposed']}"] for s, v in steps.items()])
        for pair, rows in part['against'].items():
            if rows:
                say += [f"### {pair.replace('>', '에서 ')}로 이어 풀기, 열 단계 평균 비교", '']
                table(['비교 대상', '문항', '맞힘 차이', '엄격 채점 차이', '시간', '비용'],
                      [[n, r['questions'], span(r['right'], 'p'), span(r['strict'], 'p'), span(r['seconds'], '%'),
                        span(r['usd'], '%')] for n, r in rows.items()])
        for pair, rows in part['cheaper'].items():
            if rows:
                say += [f"### {pair.replace('>', '에서 ')}로 이어 풀기, 비용이 같거나 더 싼 방법 중 가장 나은 것과 비교", '',
                        '같은 문항에서 고르고 비교했으므로 상대 쪽에 조금 유리합니다.', '']
                table(['단계', '문항', '이어 풀기', '비용($)', '가장 나은 방법', '맞힘', '비용($)', '이어 풀기만 맞힘', '그 방법만 맞힘'],
                      [[r['step'], r['n'], r['right'], r['usd']] + ([r['best'], r['best_right'], r['best_usd'], r['only_handoff'],
                        r['only_best']] if 'best' in r else ['더 싼 방법 없음', '', '', '', '']) for r in rows])
        for name, cuts in part['cuts'].items():
            pair, role = name.split()
            p, m = pair.split('>')
            say += [f"### {p}의 보통 풀이를 중간에 잘라 {m}가 {'이어 풀기' if role == 'reviewed' else '바로 답하기'}", '']
            table(['자른 곳'] + head, [[c] + nums(v) for c, v in cuts.items()])
        if part['judge']:
            say += ['### 판정기: 받은 풀이를 이어 갈지, 버리고 혼자 풀지', '']
            table(['받는 모델', '문항', '경우', '판정기', '항상 이어 풀기', '항상 혼자', '버린 수', '이어 풀기 대비', '혼자 대비', '시간(초) 판정기/이어/혼자'],
                  [[short(m), v['questions'], v['cells'], v['rule'], v['keep'], v['alone'], v['discarded'],
                    span(v['rule_vs_keep'], 'p'), span(v['rule_vs_alone'], 'p'),
                    '/'.join(str(x) for x in v['seconds'].values())] for m, v in part['judge'].items()])
    return '\n'.join(say) + '\n'


def main(name='followup-more-1227'):
    home = HERE/name
    if not home.is_dir():
        raise SystemExit('no such folder: ' + str(home))
    out, rows = build(home)
    target = HERE/(name + '-report')
    target.mkdir(exist_ok=True)
    (target/'report.json').write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding='utf8')
    (target/'report.md').write_text(markdown(out), encoding='utf8')
    with (target/'items.csv').open('w', newline='', encoding='utf8') as f:
        csv.writer(f).writerows([['dataset', 'item', 'provider', 'receiver', 'arm', 'place', 'strict', 'right', 'seconds',
                                  'usd_per_1000', 'answer_shown'], *rows])
    print(target, {d: {n: [v['right'], v['n']] for n, v in p['single'].items()} for d, p in out['datasets'].items()})


if __name__ == '__main__':
    main(*sys.argv[1:2])
