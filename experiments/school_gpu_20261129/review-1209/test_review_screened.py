"""CPU-only checks for review_screened.py against the pinned 8fbd2d07 library (mock models, no GPU).

    URP_FOLLOWUP_LIBRARY=<8fbd2d07 checkout>/src python -m pytest -q -p no:cacheprovider review-1209/test_review_screened.py
"""
import csv
import gzip
import json
import os
import sys
from pathlib import Path

import pytest

LIB = os.environ.get('URP_FOLLOWUP_LIBRARY')
if not LIB:
    pytest.skip('needs the pinned 8fbd2d07 library in URP_FOLLOWUP_LIBRARY', allow_module_level=True)
sys.path[:0] = [LIB, str(Path(__file__).resolve().parent)]

import review_continue as rc
import review_screened as rs
import study

from handoff.backend import MockBackend

SMALL, LARGE = study.MODEL_KEYS
ITEM = dict(id='aime2025/test/9', dataset='aime2025', kind='integer', question='Find the value of x.', answer='81')
CFG = dict(json.loads((Path(LIB).parent/'configs'/'controlled_qwen3_v4.json').read_text()), full_thinking_tokens=512)
ORIGINAL = 'So far 3 + 3 = 6, and squaring gives 36. Then 36 + 45 = 81, so the answer is 81.'
SCREENED = 'So far 3 + 3 = 6, and squaring gives 36. Then 36 + 45 ='


@pytest.fixture
def models():
    return {k: MockBackend(study.MODELS[k]) for k in study.MODEL_KEYS}


@pytest.fixture
def fresh(tmp_path, models, monkeypatch):
    monkeypatch.setattr(rc, 'residency', lambda m: dict(both_resident=True, separate_devices=True, models={}))
    monkeypatch.setattr(rs, 'residency', lambda m: dict(both_resident=True, separate_devices=True, models={}))
    monkeypatch.setattr(rs, 'STORE', tmp_path/'screened')
    (tmp_path/'screened').mkdir()
    return rs.ScreenedStudy(tmp_path/'screened', tmp_path, {'aime2025': [ITEM]}, {'aime2025': CFG}, 'screened-fp', (),
                            models, load_seconds={SMALL: 6.3, LARGE: 5.8})


def plain_prompt(models, provider, text):
    """The receiver request without a cue, as fixed_receiver_on and the screened replay sent it."""
    return study.solve(models[study.other(provider)], ITEM, CFG, 'full', text)


def dispatch(tmp_path, models, provider=SMALL, level=8192, method='online', text=SCREENED, name='p1'):
    res = plain_prompt(models, provider, text)
    rec = dict(item=ITEM['id'], provider=provider, receiver=study.other(provider), arm='on', seed=17,
               prompt_sha=rs.sha_text(res['stages'][0]['prompt']), raw=res, record_digest='rec-'+name)
    folder = tmp_path/'dispatch'
    (folder/'cut_requests').mkdir(parents=True, exist_ok=True)
    (folder/'pairs').mkdir(exist_ok=True)
    with gzip.open(folder/'cut_requests'/(name+'.json.gz'), 'wt', encoding='utf8') as f:
        json.dump(rec, f)
    pair = dict(key=[rs.FIXED, method, ITEM['id'], 17, provider, study.other(provider), level, 'on', 'ref'],
                action='cut', corrected_delivered=True, receiver_file='cut_requests/'+name+'.json.gz',
                receiver_record='rec-'+name, cut_sha=rs.sha_text(text), prefix_tokens=7, seconds=10.0,
                receiver_seconds=4.0, timing=rs.TIMINGS[0], corrected_answer='81', corrected_correct=True,
                original_correct=True)
    (folder/'pairs'/(name+'.json')).write_text(json.dumps(pair))
    return folder, dict(pair, file=name+'.json')


def original_point(text=ORIGINAL):
    return dict(text=text, n=20, cost=study.cost(100, 20, 30.0))


def test_screened_point_is_the_earlier_screened_prefix(tmp_path, models):
    folder, pair = dispatch(tmp_path, models)
    before = plain_prompt(models, SMALL, ORIGINAL)['stages'][0]['prompt']
    point, ref = rs.screened_point(pair, original_point(), before, folder)
    assert point['text'] == SCREENED and point['n'] == 7
    assert point['cost'] == study.cost(100, 7, 6.0)  # donor time = pair seconds - receiver seconds
    assert ref['prompt'].endswith('<think>\n'+SCREENED+'\n') and ref['previous_correct'] is True
    assert ref['model'] == LARGE and ref['timing'] == rs.TIMINGS[0]


@pytest.mark.parametrize('change, message', [
    (dict(cut_sha='0'*64), 'screened cut text changed'),
    (dict(receiver_record='other'), 'screened request identity changed'),
    (dict(timing=None), 'screened donor timing missing'),
    (dict(receiver_seconds=10.0), 'screened donor timing missing'),
    (dict(prefix_tokens=25), 'not an earlier point'),
    (dict(action='keep'), 'not a delivered screened cut'),
])
def test_screened_point_refuses_changed_records(tmp_path, models, change, message):
    folder, pair = dispatch(tmp_path, models)
    before = plain_prompt(models, SMALL, ORIGINAL)['stages'][0]['prompt']
    with pytest.raises(RuntimeError, match=message):
        rs.screened_point(dict(pair, **change), original_point(), before, folder)


def test_screened_point_needs_the_same_question_and_an_earlier_cut(tmp_path, models):
    folder, pair = dispatch(tmp_path, models)
    other_question = plain_prompt(models, SMALL, ORIGINAL)['stages'][0]['prompt'].replace('Find', 'Seek')
    with pytest.raises(RuntimeError, match='question and template'):
        rs.screened_point(pair, original_point(), other_question, folder)
    unrelated = 'A different line of reasoning that ends elsewhere.'
    before = plain_prompt(models, SMALL, unrelated)['stages'][0]['prompt']
    with pytest.raises(RuntimeError, match='not an earlier point'):
        rs.screened_point(pair, original_point(unrelated), before, folder)


def screened_cell(tmp_path, models, provider=SMALL, method='online', level=8192, name='p1', text=SCREENED):
    folder, pair = dispatch(tmp_path, models, provider, level, method, text, name)
    before = plain_prompt(models, provider, ORIGINAL)['stages'][0]['prompt']
    point, ref = rs.screened_point(pair, original_point(), before, folder)
    return dict(item=ITEM, provider=provider, method=method, level=level, point=original_point(),
                full_cost=study.cost(100, 40, 50.0), source_ref='ref-'+name, stop='natural', action='cut',
                screened_point=point, screened_ref=ref, previous_review=None, previous_on_correct=True,
                previous_screened_correct=True)


@pytest.mark.parametrize('provider', [SMALL, LARGE])
def test_screened_request_is_the_earlier_request_plus_the_cue(tmp_path, models, fresh, provider):
    cell = screened_cell(tmp_path, models, provider)
    row = rs.screened_row(fresh, cell, {})
    key = (rs.SCREENED, 'online', ITEM['id'], 17, provider, study.other(provider), 8192, rc.ARM, 'ref-p1')
    raw = fresh.store.read('results', key)
    sent = raw['receiver_raw']['stages'][0]
    assert sent['prompt'] == cell['screened_ref']['prompt'][:-1] + rc.CUES[provider] + '\n'
    assert sent['seed'] == cell['screened_ref']['seed'] and sent['sampling'] == cell['screened_ref']['sampling']
    assert raw['prefix_text'] == SCREENED and raw['source_at_boundary']['seconds'] == 6.0
    assert not raw['exposure']['gold_selection_candidate'] and not row['answer_exposure_candidate']
    assert row['delivered'] and row['store'] == 'screened' and row['previous_screened_correct'] is True
    assert row['seconds'] == pytest.approx(6.0 + raw['receiver_cost']['seconds']) and row['reused_from'] == ''


def test_identical_screened_requests_share_one_measurement(tmp_path, models, fresh, monkeypatch):
    first = screened_cell(tmp_path, models, level=16384, name='p1')
    second = screened_cell(tmp_path, models, method='offline', level=100, name='p2')
    memo = {}
    a = rs.screened_row(fresh, first, memo)
    monkeypatch.setattr(study, 'solve', lambda *x, **k: pytest.fail('identical request measured twice'))
    b = rs.screened_row(fresh, second, memo)
    assert a['correct'] == b['correct'] and a['predicted'] == b['predicted'] and b['reused_from']
    assert b['receiver_seconds'] == a['receiver_seconds'] and b['source_ref'] == 'ref-p2'
    # Saved rows are served again without any request.
    assert rs.screened_row(fresh, second, {})['row_digest'] == b['row_digest']


def test_a_wrong_screened_request_is_refused(tmp_path, models, fresh):
    cell = screened_cell(tmp_path, models)
    cell['screened_ref'] = dict(cell['screened_ref'], seed=cell['screened_ref']['seed'] + 1)
    with pytest.raises(RuntimeError, match='seed, sampling or model'):
        rs.screened_row(fresh, cell, {})


def plain_cell(action, provider, method, level, previous=None, text=ORIGINAL):
    point = original_point(text) if action != 'no_delivery' else dict(error='no_sentence_boundary')
    return dict(item=ITEM, provider=provider, method=method, level=level, point=point,
                full_cost=study.cost(100, 40, 50.0), source_ref='ref-%s-%s-%s' % (provider, method, level),
                stop='natural', action=action, previous_review=previous, previous_on_correct=False,
                previous_screened_correct=False)


def test_run_cells_screens_first_then_runs_the_answer_visible_prefixes(tmp_path, models, fresh, monkeypatch):
    calls = []
    real = study.solve
    monkeypatch.setattr(study, 'solve', lambda *a, **k: calls.append(a[-1]) or real(*a, **k))
    done = dict(fresh.compact(fresh.store.save('results', ('x',), dict(
        phase=rc.PHASE, method='online', dataset='aime2025', item=ITEM['id'], seed=17, provider=SMALL,
        receiver=LARGE, level=8192, arm=rc.ARM, delivered=True, status='completed', correct=True, predicted='81',
        observed='receiver_correct', prefix_tokens=20, source_ref='prev', prefix_text=ORIGINAL,
        official_answer='81', cost_to_boundary=study.cost(1, 1, 1), cost_including_full_donor=None,
        receiver_cost=study.cost(1, 1, 1), source_at_boundary=study.cost(1, 1, 1),
        exposure=dict(detector_version=7)))))
    cells = []
    for i, (provider, method, level) in enumerate(rc.cohort(ITEM)):
        if i == 0:
            cells.append(plain_cell('keep', provider, method, level, previous=done))
        elif i == 1:
            cells.append(plain_cell('no_delivery', provider, method, level))
        elif i in (2, 3):
            cells.append(screened_cell(tmp_path, models, provider, method, level, name='c%d' % i))
        else:
            cells.append(plain_cell('keep', provider, method, level, text=ORIGINAL[:30+i]))
    folder = tmp_path/'report'
    folder.mkdir()
    rows = rs.run_cells(fresh, cells, folder)
    screened = [r for r in rows if r['condition'] == 'screened']
    original = [r for r in rows if r['condition'] == 'original']
    assert len(screened) == len(original) == 14
    # cells 2 and 3 share one screened request; the answer-visible prefixes run last
    assert calls.count(SCREENED + rc.CUES[cells[2]['provider']]) == 1
    assert calls[-2:] == [ORIGINAL + rc.CUES[cells[2]['provider']]] * 2
    assert sum(r['store'] == 'review-1209' for r in screened) == 1
    with (folder/'screened-summary.csv').open(encoding='utf-8-sig') as f:
        summary = list(csv.DictReader(f))
    assert sum(int(s['n']) for s in summary) == 14 and sum(int(s['screened_cut']) for s in summary) == 2
    assert json.loads((folder/'status.json').read_text())['finished'] is True


def test_screened_pairs_keeps_only_aime_fixed_receiver_on(tmp_path, models):
    folder, _ = dispatch(tmp_path, models)
    (folder/'pairs'/'other.json').write_text(json.dumps(dict(key=['aime_online', 'online', ITEM['id'], 17, SMALL, LARGE,
                                                                   8192, 'off_B', 'r'], action='keep')))
    pairs = rs.screened_pairs(folder)
    assert list(pairs) == [(ITEM['id'], SMALL, 'online', 8192)]
    (folder/'pairs'/'twin.json').write_text((folder/'pairs'/'p1.json').read_text())
    with pytest.raises(RuntimeError, match='unexpected screened pair'):
        rs.screened_pairs(folder)


def test_plan_matches_its_saved_json(tmp_path, models):
    folder, pair = dispatch(tmp_path, models)
    p, signature = rs.plan('orig', 'prev', {('a',): pair})
    study.atomic_json(tmp_path/'protocol.json', dict(plan=p, fingerprint=signature))
    assert study.read_json(tmp_path/'protocol.json') == dict(plan=p, fingerprint=signature)
