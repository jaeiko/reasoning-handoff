import gzip
import json

import followup_more_report as r


def save(home, model, role, name, **rec):
    path = home/model/role
    path.mkdir(parents=True, exist_ok=True)
    base = dict(dataset='mmlupro', item='mmlupro/test/' + name.split('-')[0], gold='B', sent=True, seconds=10.0,
                input_tokens=100, output_tokens=1000, correct=False, predicted='A', status='completed',
                record_digest=f'{model}{role}{name}')
    with gzip.open(path/(name + '.json.gz'), 'wt', encoding='utf8') as f:
        json.dump({**base, **rec}, f)


def store(tmp_path, closed=True):
    home = tmp_path/'s'
    for i in '12':
        for m in r.MODELS:
            right = dict(correct=True, predicted='B') if m == 'qwen3_8b' else {}
            for role in ('alone', 'provider', 'direct'):
                save(home, m, role, i, **right)
            (home/m/'status.json').write_text('{"state": "completed"}')
    got = dict(provider='qwen3_8b', step=3, prefix_sha='x', prefix_tokens=200, provider_seconds=4.0, output_tokens=100)
    save(home, 'qwen3_4b', 'reviewed', '1-s', **got, correct=True, predicted='B')
    save(home, 'qwen3_4b', 'reviewed', '2-s', **got, predicted=None, status='quality_failure', termination='incomplete',
         text='so <answer>B</answer>', gold_selection=True)
    if closed:
        save(tmp_path/'s-close', 'qwen3_4b', 'closed', '2-s', completes='qwen3_4breviewed2-s', correct=False, output_tokens=5,
             seconds=1.0)
    return home


def test_open_thinking_is_read_until_the_closed_answer_exists(tmp_path):
    out, _ = r.build(store(tmp_path, closed=False))
    step = out['datasets']['mmlupro']['steps']['8B>4B reviewed'][3]
    assert (step['n'], step['strict'], step['right'], out['still_open']) == (2, 1, 2, 1)
    assert (step['not_exposed'], step['not_exposed_right']) == (1, 1)


def test_closed_answer_wins_and_its_time_is_added(tmp_path):
    out, rows = r.build(store(tmp_path))
    step = out['datasets']['mmlupro']['steps']['8B>4B reviewed'][3]
    assert (step['right'], step['seconds'], out['still_open'], out['closed_answers']) == (1, 14.5, 0, 1)
    usd = (.035 * 100 + .138 * 200 + .03 * 200) / 1000 + .03 * 5 / 2 / 1000
    assert abs(step['usd'] - usd) < 1e-4 and len(rows) == 14


def test_comparisons_use_only_methods_of_the_same_or_lower_cost(tmp_path):
    part = r.build(store(tmp_path))[0]['datasets']['mmlupro']
    best = part['cheaper']['8B>4B'][0]
    assert best['best'].startswith('4B') and (best['only_handoff'], best['only_best']) == (1, 0)
    assert part['against']['8B>4B']['8B 혼자 풀기']['right'][0] == -50.0


def test_judge_adds_its_own_time_and_solves_alone_when_it_discards(tmp_path):
    home = store(tmp_path)
    for i, doubt in (('1', 1.0), ('2', -1.0)):
        got = dict(provider='qwen3_4b', prefix_sha='c' + i, cells=['online:256'], prefix_tokens=50, provider_seconds=2.0)
        save(home, 'qwen3_8b', 'continued', i, **got)
        save(home, 'qwen3_8b', 'probe', i, prefix_sha='c' + i, cells=['online:256'], gate='think_path', doubt=doubt, seconds=1.0)
    j = r.build(home)[0]['datasets']['mmlupro']['judge']['qwen3_8b']
    assert (j['rule'], j['keep'], j['alone'], j['discarded'], j['seconds']['rule']) == (1, 0, 2, 1, 13.0)


def test_files_are_written_for_a_store_that_is_not_finished(tmp_path, monkeypatch):
    home = store(tmp_path, closed=False)
    (home/'qwen3_8b'/'status.json').write_text('{"state": "running"}')
    monkeypatch.setattr(r, 'HERE', tmp_path)
    r.main('s')
    text = (tmp_path/'s-report'/'report.md').read_text()
    assert '아직 다 끝나지 않았거나' in text and '8B의 10단계 풀이를 4B가 받아' in text
    assert (tmp_path/'s-report'/'items.csv').read_text().count('\n') == 15
