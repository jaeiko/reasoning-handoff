"""CPU-only checks for review_rerun.py against the pinned 8fbd2d07 library (mock models, no GPU).

    URP_FOLLOWUP_LIBRARY=<8fbd2d07 checkout>/src python -m pytest -q -p no:cacheprovider review-1211/
"""
import csv
import json
import os
import sys
from pathlib import Path

import pytest

LIB = os.environ.get('URP_FOLLOWUP_LIBRARY')
if not LIB:
    pytest.skip('needs the pinned 8fbd2d07 library in URP_FOLLOWUP_LIBRARY', allow_module_level=True)
HERE = Path(__file__).resolve().parent
sys.path[:0] = [LIB, str(HERE), str(HERE.parent/'review-1209')]

import calibrate_review as cal
import review_continue as rc
import review_rerun as rr
import review_screened as rs
import study
import test_review_screened as t

from handoff.backend import MockBackend

SMALL, LARGE = study.MODEL_KEYS
ITEM = t.ITEM
PROMPTS = ('user', 'sofar', 'sofar_strict', 'note', 'note_sofar', 'note_sofar_strict', 'external',
           'first', 'first_strict', 'first_recompute', 'colon', 'first_restart', 'note_first', 'external_first')


@pytest.fixture
def models():
    return {k: MockBackend(study.MODELS[k]) for k in study.MODEL_KEYS}


@pytest.fixture
def make(tmp_path, models, monkeypatch):
    monkeypatch.setattr(rc, 'residency', lambda m: dict(both_resident=True, separate_devices=True, models={}))

    def fresh(candidate):
        store = tmp_path/candidate
        store.mkdir(exist_ok=True)
        return rr.RerunStudy(store, tmp_path, {'aime2025': [ITEM]}, {'aime2025': t.CFG}, 'rerun-fp', (), models,
                             load_seconds={SMALL: 6.3, LARGE: 5.8}, candidate=candidate)
    return fresh


def raw_of(fresh, phase, cell):
    return fresh.store.read('results', (phase, cell['method'], ITEM['id'], 17, cell['provider'],
                                        study.other(cell['provider']), cell['level'], fresh.arm, cell['source_ref']))


def test_only_review_prompts_of_the_calibration_can_run():
    assert [n for n in cal.CANDIDATES if n not in ('plain', 'plain_s18', 'v3')] == list(PROMPTS)
    for name in ('plain', 'plain_s18', 'v3', 'nope'):
        with pytest.raises(RuntimeError, match='not a review prompt'):
            rr.spec_of(name)


@pytest.mark.parametrize('name', PROMPTS)
@pytest.mark.parametrize('provider', [SMALL, LARGE])
def test_build_places_the_cue_the_note_or_the_reasoning(make, name, provider):
    fresh, spec = make(name), cal.CANDIDATES[name]
    asked, prefix, prompt = fresh.build(ITEM, provider, t.ORIGINAL)
    head = prompt.split('<think>\n')[0]
    assert prompt.count('<think>\n') == 1 and head.index(ITEM['question']) < head.index('Return a single integer')
    if 'external' in spec:  # the thinking holds at most the opening of the check, none of the provider's reasoning
        assert prefix == spec['cue'][provider] == ('' if name == 'external' else cal.OPEN_EXTERNAL)
        assert prompt.endswith('<think>\n' + (prefix + '\n' if prefix else ''))
        assert '--- reasoning so far ---\n' + t.ORIGINAL + '\n--- end of the reasoning so far ---' in head
    else:
        assert prefix == t.ORIGINAL + spec['cue'][provider] and prompt.endswith('<think>\n' + prefix + '\n')
        assert (spec['note'][provider] in head) if spec['note'][provider] else (asked is ITEM)
        assert t.ORIGINAL not in head
    sent = study.solve(fresh.models[study.other(provider)], asked, t.CFG, 'full', prefix)['stages'][0]['prompt']
    assert sent == prompt  # the planned prompt is the one the pinned solver sends


@pytest.mark.parametrize('name', PROMPTS)
def test_a_keep_cell_gets_its_original_prefix_with_the_review_prompt(make, name):
    fresh = make(name)
    cell = t.plain_cell('keep', SMALL, 'online', 8192)
    memo = {}
    row = rr.first_pass_row(fresh, cell, memo)
    raw = raw_of(fresh, rr.PHASE, cell)
    _, prefix, prompt = fresh.build(ITEM, SMALL, t.ORIGINAL)
    assert raw['receiver_raw']['stages'][0]['prompt'] == prompt and raw['prompt_sha'] == rs.sha_text(prompt)
    assert raw['receiver_raw']['stages'][0]['seed'] == study.case_seed(17, ITEM['id'], fresh.models[LARGE].spec.key)
    assert raw['prefix_text'] == t.ORIGINAL and raw['prefix_tokens'] == 20 and raw['screened'] is None
    assert raw['review_cue'] == cal.CANDIDATES[name]['cue'][SMALL] and raw['review_note'] == cal.CANDIDATES[name]['note'][SMALL]
    assert (raw['handed_as'], bool(raw['review_external'])) == (('question_turn', True) if name.startswith('external')
                                                                else ('thinking', False))
    assert row['phase'] == rr.PHASE and row['arm'] == 'review_' + name and row['candidate'] == name
    assert row['delivered'] and row['status'] == 'completed' and row['reused_from'] == ''
    assert 0 < row['room'] <= t.CFG['full_thinking_tokens'] and row['receiver_output'] > 0
    assert row['seconds'] == pytest.approx(30.0 + raw['receiver_cost']['seconds'])  # provider to the cut + receiver
    assert row['both_resident'] is True and row['answer_exposure_candidate'] is True  # ORIGINAL shows the answer
    assert memo == {(LARGE, raw['prompt_sha']): raw}


@pytest.mark.parametrize('name', ['user', 'sofar', 'sofar_strict', 'first', 'first_strict', 'first_recompute', 'colon',
                                  'first_restart'])
def test_a_cut_cell_gets_the_earlier_screened_request_plus_the_cue(tmp_path, models, make, name):
    fresh = make(name)
    cell = t.screened_cell(tmp_path, models, SMALL)
    row = rr.first_pass_row(fresh, cell, {})
    raw = raw_of(fresh, rr.SCREENED, cell)
    sent = raw['receiver_raw']['stages'][0]
    assert sent['prompt'] == cell['screened_ref']['prompt'][:-1] + cal.CANDIDATES[name]['cue'][SMALL] + '\n'
    assert sent['seed'] == cell['screened_ref']['seed'] and sent['sampling'] == cell['screened_ref']['sampling']
    assert raw['prefix_text'] == t.SCREENED and raw['source_at_boundary']['seconds'] == 6.0
    assert raw['screened']['previous_correct'] is True and 'prompt' not in raw['screened']
    assert row['phase'] == rr.SCREENED and not row['answer_exposure_candidate'] and row['donor_timing'] == rs.TIMINGS[0]


@pytest.mark.parametrize('name', ['note', 'note_sofar_strict', 'note_first', 'external', 'external_first'])
def test_a_cut_cell_with_a_note_keeps_the_seed_and_sampling_of_the_earlier_request(tmp_path, models, make, name):
    fresh = make(name)
    cell = t.screened_cell(tmp_path, models, LARGE)
    rr.first_pass_row(fresh, cell, {})
    sent = raw_of(fresh, rr.SCREENED, cell)['receiver_raw']['stages'][0]
    assert sent['prompt'] != cell['screened_ref']['prompt'] and 'larger model (Qwen3-8B)' in sent['prompt']
    assert sent['seed'] == cell['screened_ref']['seed'] and sent['sampling'] == cell['screened_ref']['sampling']


@pytest.mark.parametrize('change, message', [
    (dict(seed=1), 'seed, sampling or model'),
    (dict(model=SMALL), 'seed, sampling or model'),
    (dict(prompt='another question<think>\nSo far\n'), 'earlier screened request plus the cue'),
])
def test_a_cut_cell_refuses_a_request_that_differs_from_the_earlier_one(tmp_path, models, make, change, message):
    fresh = make('sofar')
    cell = t.screened_cell(tmp_path, models, SMALL)
    cell['screened_ref'] = dict(cell['screened_ref'], **change)
    with pytest.raises(RuntimeError, match=message):
        rr.first_pass_row(fresh, cell, {})


def test_identical_requests_share_one_measurement(tmp_path, models, make, monkeypatch):
    fresh = make('note_sofar')
    first = t.screened_cell(tmp_path, models, level=16384, name='p1')
    second = t.screened_cell(tmp_path, models, method='offline', level=100, name='p2')
    keep_a = t.plain_cell('keep', SMALL, 'online', 36864, text='The whole reasoning.')
    keep_b = t.plain_cell('keep', SMALL, 'offline', 75, text='The whole reasoning.')
    third = t.screened_cell(tmp_path, models, method='offline', level=75, name='p3')
    memo = {}
    a, c = rr.first_pass_row(fresh, first, memo), rr.first_pass_row(fresh, keep_a, memo)
    monkeypatch.setattr(study, 'solve', lambda *x, **k: pytest.fail('identical request measured twice'))
    b, d = rr.first_pass_row(fresh, second, memo), rr.first_pass_row(fresh, keep_b, memo)
    assert (a['correct'], a['predicted'], a['receiver_seconds']) == (b['correct'], b['predicted'], b['receiver_seconds'])
    assert b['reused_from'] and b['source_ref'] == 'ref-p2' and d['reused_from'] and d['source_ref'] != c['source_ref']
    assert len(memo) == 2  # reused rows are not measurements
    # Saved rows are served again without a request, and the measured ones refill an empty memo.
    again = {}
    assert rr.first_pass_row(fresh, first, again)['row_digest'] == a['row_digest']
    assert rr.first_pass_row(fresh, second, again)['row_digest'] == b['row_digest'] and len(again) == 1
    assert rr.first_pass_row(fresh, third, again)['reused_from']


def test_a_cell_without_a_usable_prefix_is_recorded_as_not_delivered(make, monkeypatch):
    fresh = make('sofar')
    monkeypatch.setattr(study, 'solve', lambda *x, **k: pytest.fail('nothing to send'))
    cell = t.plain_cell('no_delivery', LARGE, 'offline', 50)
    row = rr.first_pass_row(fresh, cell, {})
    assert not row['delivered'] and row['status'] == 'not_delivered' and row['observed'] == 'no_sentence_boundary'
    assert row['correct'] is False and row['prefix_tokens'] == 0 and row['room'] is None
    assert row['seconds'] == 50.0  # the provider's full cost, as in the first run


def cohort_cells(tmp_path, models):
    cells = []
    for i, (provider, method, level) in enumerate(rc.cohort(ITEM)):
        if i == 1:
            cells.append(t.plain_cell('no_delivery', provider, method, level))
        elif i in (2, 3):
            cells.append(t.screened_cell(tmp_path, models, provider, method, level, name='c%d' % i))
        else:
            cells.append(t.plain_cell('keep', provider, method, level, text=t.ORIGINAL[:30+i]))
    return cells


def test_run_cells_screens_first_then_runs_the_answer_visible_prefixes(tmp_path, models, make, monkeypatch):
    fresh = make('sofar_strict')
    cue = cal.CANDIDATES['sofar_strict']['cue']
    cells = cohort_cells(tmp_path, models)
    calls = []
    real = study.solve
    monkeypatch.setattr(study, 'solve', lambda *a, **k: calls.append(a[-1]) or real(*a, **k))
    folder = tmp_path/'report'
    folder.mkdir()
    with pytest.raises(RuntimeError, match='unknown item'):
        rr.run_cells(fresh, cells, folder, only=['aime2025/test/3'])
    rows = rr.run_cells(fresh, cells, folder, only=[ITEM['id']])
    assert json.loads((folder/'status.json').read_text()) == dict(
        finished=False, rows=28, at=json.loads((folder/'status.json').read_text())['at'], phase=rr.SCREENED,
        candidate='sofar_strict')
    screened = [r for r in rows if r['condition'] == 'screened']
    original = [r for r in rows if r['condition'] == 'original']
    assert len(screened) == len(original) == 14 and all(r['store'] == 'review-1211' for r in rows)
    # cells 2 and 3 share one screened request and one answer-visible request; those run last
    assert calls.count(t.SCREENED + cue[cells[2]['provider']]) == 1
    assert calls[-1] == t.ORIGINAL + cue[cells[2]['provider']] and len(calls) == 11 + 1 + 1
    assert [r['phase'] for r in screened].count(rr.SCREENED) == 2
    assert sum(not r['delivered'] for r in screened) == 1
    with (folder/'screened-summary.csv').open(encoding='utf-8-sig') as f:
        summary = list(csv.DictReader(f))
    assert sum(int(s['n']) for s in summary) == 14 and sum(int(s['screened_cut']) for s in summary) == 2
    # The complete run serves the saved rows and marks the report finished.
    monkeypatch.setattr(study, 'solve', lambda *a, **k: pytest.fail('saved rows are not measured again'))
    assert [r['row_digest'] for r in rr.run_cells(fresh, cells, folder)] == [r['row_digest'] for r in rows]
    assert json.loads((folder/'status.json').read_text())['finished'] is True
    assert json.loads((fresh.root/'status.json').read_text())['state'] == 'running'


def test_plan_names_the_prompt_and_matches_its_saved_json(tmp_path, models, monkeypatch):
    monkeypatch.setattr(rr, 'FILES', ())
    _, pair = t.dispatch(tmp_path, models)
    p, signature = rr.plan('external', 'orig', 'prev', {('a',): pair})
    study.atomic_json(tmp_path/'protocol.json', dict(plan=p, fingerprint=signature))
    assert study.read_json(tmp_path/'protocol.json') == dict(plan=p, fingerprint=signature)
    assert p['candidate'] == 'external' and p['arm'] == 'review_external' and p['external'] == cal.EXTERNAL
    assert rr.plan('sofar', 'orig', 'prev', {('a',): pair})[1] != signature
    assert rr.plan('sofar', 'orig', 'prev', {('a',): pair})[0]['cue'] == cal.CANDIDATES['sofar']['cue']


def test_run_writes_the_protocol_and_refuses_a_changed_one(tmp_path, models, monkeypatch):
    monkeypatch.setattr(rc, 'residency', lambda m: dict(both_resident=True, separate_devices=True, models={}))
    monkeypatch.setattr(rr, 'HERE', tmp_path/'review-1211')
    monkeypatch.setattr(rr, 'FILES', ())
    _, pair = t.dispatch(tmp_path, models)
    cells = cohort_cells(tmp_path, models)
    monkeypatch.setattr(rs, 'prepare', lambda: ({'aime2025': [ITEM]}, {'aime2025': t.CFG}, 'orig', 'prev',
                                                {('a',): pair}, cells))
    monkeypatch.setattr(rc, 'load_models', lambda cfg: (models, {SMALL: 1.0, LARGE: 1.0}))
    monkeypatch.setattr(rr.base, 'BASE', tmp_path)
    monkeypatch.setattr(rr.base, 'ARCHIVE', tmp_path)
    monkeypatch.setattr(MockBackend, 'close', lambda self: None, raising=False)
    rr.run('note_sofar', [ITEM['id']])
    store = tmp_path/'review-1211'/'note_sofar'
    assert study.read_json(store/'status.json')['state'] == 'items_done'
    assert study.read_json(store/'protocol.json')['plan']['candidate'] == 'note_sofar'
    rr.run('note_sofar')
    assert study.read_json(store/'status.json')['state'] == 'completed'
    assert study.read_json(store/'stages'/rr.SCREENED/'status.json')['finished'] is True
    monkeypatch.setattr(rs, 'prepare', lambda: ({'aime2025': [ITEM]}, {'aime2025': t.CFG}, 'another', 'prev',
                                                {('a',): pair}, cells))
    with pytest.raises(RuntimeError, match='protocol of this candidate changed'):
        rr.run('note_sofar')
    with pytest.raises(RuntimeError, match='not a review prompt'):
        rr.run('plain')
