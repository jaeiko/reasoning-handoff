"""CPU-only checks for review_continue.py against the pinned 8fbd2d07 library (mock models, no GPU).

    URP_FOLLOWUP_LIBRARY=<8fbd2d07 checkout>/src python -m pytest -q -p no:cacheprovider review-1209/test_review_continue.py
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
if 'handoff' in sys.modules and not sys.modules['handoff'].__file__.startswith(LIB):
    pytest.skip('another handoff library is already imported', allow_module_level=True)
sys.path[:0] = [LIB, str(Path(__file__).resolve().parent)]

import review_continue as rc
import study

from handoff.backend import MockBackend

SMALL, LARGE = study.MODEL_KEYS
ITEM = dict(id='aime2025/test/9', dataset='aime2025', kind='integer', question='Find the value of x.', answer='0')
CFG = dict(json.loads((Path(LIB).parent/'configs'/'controlled_qwen3_v4.json').read_text()), full_thinking_tokens=512)


@pytest.fixture
def models():
    return {k: MockBackend(study.MODELS[k]) for k in study.MODEL_KEYS}


@pytest.fixture
def fresh(tmp_path, models, monkeypatch):
    monkeypatch.setattr(rc, 'residency', lambda m: dict(both_resident=True, separate_devices=True, models={}))
    return rc.ReviewStudy(tmp_path/'review', tmp_path, {'aime2025': [ITEM]}, {'aime2025': CFG}, 'review-fp', (),
                          models, load_seconds={SMALL: 6.3, LARGE: 5.8})


def boundary(text='So far x = 3 - 3 and I keep simplifying.', n=12, seconds=2.0):
    return dict(text=text, n=n, cost=study.cost(100, n, seconds))


def test_cue_depends_on_who_wrote_the_prefix():
    assert rc.cue_for(SMALL) != rc.cue_for(LARGE)
    for cue in rc.CUES.values():
        assert 'right direction for this problem' in cue and 'If it is wrong' in cue
    assert 'each step carefully' in rc.cue_for(SMALL) and 'most likely right' in rc.cue_for(LARGE)
    for cue in rc.CUES.values():
        assert cue.startswith('\n\n') and '</think>' not in cue and '<answer>' not in cue
        assert not cue.rstrip().endswith('.')  # an open sentence keeps the receiver thinking
    with pytest.raises(RuntimeError):
        rc.cue_for('qwen3_14b')


def test_reviewed_prefix_keeps_the_text_and_rejects_empty():
    assert rc.reviewed_prefix('abc', SMALL) == 'abc' + rc.CUES[SMALL]
    for empty in ('', '  \n', None):
        with pytest.raises(RuntimeError):
            rc.reviewed_prefix(empty, SMALL)


def test_generation_metrics():
    stage = dict(model=LARGE, request_seconds=11.0,
                 generation=dict(input_tokens=500, output_tokens=201, generation_seconds=10.0,
                                 first_forward_seconds=0.5, peak_allocated_bytes=7))
    m = rc.generation_metrics([stage])[0]
    assert m['tokens_per_second'] == pytest.approx(20.1) and m['decode_tokens_per_second'] == pytest.approx(200/9.5)
    assert m['prefill_seconds'] == 0.5 and m['request_seconds'] == 11.0 and m['model'] == LARGE
    empty = rc.generation_metrics([dict(generation=dict(output_tokens=0, generation_seconds=None))])[0]
    assert empty['tokens_per_second'] is None and empty['decode_tokens_per_second'] is None


@pytest.mark.parametrize('provider', [SMALL, LARGE])
def test_receiver_continues_the_same_thought_after_the_cue(fresh, provider, monkeypatch):
    b = boundary()
    row = fresh.receive(rc.PHASE, 'online', ITEM, provider, 8192, 'on', b, study.cost(100, 50, 9.0), 'ref', 'natural')
    key = (rc.PHASE, 'online', ITEM['id'], 17, provider, study.other(provider), 8192, rc.ARM, 'ref')
    raw = fresh.store.read('results', key)
    prompt = raw['receiver_raw']['stages'][0]['prompt']
    assert prompt.endswith('<think>\n' + b['text'] + rc.CUES[provider] + '\n')
    assert raw['receiver_raw']['stages'][0]['model'] == study.other(provider) == raw['receiver']
    assert raw['arm'] == rc.ARM and raw['review_cue'] == rc.CUES[provider] and raw['prefix_text'] == b['text']
    assert raw['model_load_seconds'] == {SMALL: 6.3, LARGE: 5.8} and raw['residency']['both_resident']
    assert row['delivered'] and row['status'] == 'completed' and row['both_resident']
    assert row['seconds'] == pytest.approx(2.0 + raw['receiver_cost']['seconds'])
    assert row['source_seconds'] == 2.0 and row['receiver_output'] == raw['receiver_cost']['output'] > 0
    # A second call is served from the saved record and never reruns the receiver.
    monkeypatch.setattr(study, 'solve', lambda *a, **k: pytest.fail('receiver ran twice'))
    assert fresh.receive(rc.PHASE, 'online', ITEM, provider, 8192, 'on', b, study.cost(100, 50, 9.0), 'ref', 'natural') == row


def test_missing_cut_is_recorded_without_a_receiver_request(fresh, monkeypatch):
    monkeypatch.setattr(study, 'solve', lambda *a, **k: pytest.fail('no receiver request expected'))
    row = fresh.receive(rc.PHASE, 'offline', ITEM, SMALL, 25, 'on', dict(error='no_sentence_boundary'),
                        study.cost(100, 50, 9.0), 'ref', 'natural')
    assert not row['delivered'] and row['status'] == 'not_delivered' and row['observed'] == 'no_sentence_boundary'
    assert row['seconds'] == 9.0 and row['receiver_seconds'] == 0 and row['both_resident'] is None


def test_other_arms_and_phases_are_refused(fresh):
    for phase, arm in ((rc.PHASE, 'off_B'), ('fixed_receiver_on', 'on')):
        with pytest.raises(RuntimeError):
            fresh.receive(phase, 'online', ITEM, SMALL, 8192, arm, boundary(), study.cost(1, 1, 1), 'ref', 'x')


def saved_link(tmp_path, models, text='So far x = 3 - 3.'):
    saved = study.Study(tmp_path/'saved', tmp_path, {'aime2025': [ITEM]}, {'aime2025': CFG}, 'orig', (), models)
    cut = study.cost(100, 9, 3.0)
    src = saved.store.save('sources', study.source_key('online', ITEM, SMALL, 8192),
                           dict(cuts={'8192': dict(text=text, n=9, cost=cut)}, full_cost=study.cost(100, 40, 8.0),
                                stop='natural'))
    key = ('aime_online', 'online', ITEM['id'], 17, SMALL, LARGE, 8192, 'off_B', src['record_digest'])
    off = saved.store.save('results', key, dict(prefix_text=text, prefix_prepared=True, prefix_tokens=9,
                                                source_at_boundary=cut, source_ref=src['record_digest'],
                                                source_stop='natural', observed='x'))
    arm = dict(phase='aime_online', source_ref=src['record_digest'], row_digest=off['record_digest'])
    return saved, {(ITEM['id'], SMALL, 'online', 8192): {'off_B': arm, 'off_A': dict(arm)}}


def test_receiver_row_uses_the_saved_cut_and_timing(tmp_path, models, fresh):
    saved, index = saved_link(tmp_path, models)
    row = rc.receiver_row(saved, fresh, ITEM, SMALL, 'online', 8192, index)
    raw = fresh.store.read('results', (rc.PHASE, 'online', ITEM['id'], 17, SMALL, LARGE, 8192, rc.ARM,
                                       index[(ITEM['id'], SMALL, 'online', 8192)]['off_B']['source_ref']))
    assert raw['prefix_text'] == 'So far x = 3 - 3.' and raw['source_at_boundary']['seconds'] == 3.0
    assert row['source_seconds'] == 3.0 and row['delivered']


def test_receiver_row_refuses_a_changed_saved_cut(tmp_path, models, fresh):
    saved, index = saved_link(tmp_path, models)
    saved.store.save('sources', study.source_key('online', ITEM, SMALL, 8192),
                     dict(cuts={'8192': dict(text='edited', n=9, cost=study.cost(100, 9, 3.0))},
                          full_cost=study.cost(100, 40, 8.0), stop='natural'))
    with pytest.raises(RuntimeError, match='wrong fixed-cut source'):
        rc.receiver_row(saved, fresh, ITEM, SMALL, 'online', 8192, index)
    other = dict(index[(ITEM['id'], SMALL, 'online', 8192)]['off_A'], source_ref='different')
    index[(ITEM['id'], SMALL, 'online', 8192)]['off_A'] = other
    with pytest.raises(RuntimeError, match='saved OFF source link changed'):
        rc.receiver_row(saved, fresh, ITEM, SMALL, 'online', 8192, index)


def test_report_pairs_each_row_with_the_previous_on_row(tmp_path, fresh):
    base_csv = tmp_path/'fixed.csv'
    with base_csv.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['item', 'provider', 'method', 'level', 'arm', 'correct', 'seconds', 'tokens',
                                          'solo_full_correct'])
        w.writeheader()
        w.writerow(dict(item=ITEM['id'], provider=SMALL, method='online', level=8192, arm='on', correct='False',
                        seconds='100.5', tokens='9000', solo_full_correct='True'))
        w.writerow(dict(item=ITEM['id'], provider=SMALL, method='online', level=8192, arm='off_B', correct='True',
                        seconds='3', tokens='10', solo_full_correct='True'))
    rows = [fresh.receive(rc.PHASE, 'online', ITEM, SMALL, 8192, 'on', boundary(), study.cost(100, 50, 9.0), 'r', 'n'),
            fresh.receive(rc.PHASE, 'offline', ITEM, SMALL, 25, 'on', dict(error='e'), study.cost(100, 50, 9.0), 'r', 'n')]
    folder = tmp_path/'out'
    folder.mkdir()
    summary = rc.write_report(folder, rows, finished=False, baseline_path=base_csv)
    online = next(s for s in summary if s['method'] == 'online')
    assert online['previous_on_rows'] == 1 and online['previous_on_correct'] == 0
    assert online['receiver_solo_full_correct'] == 1 and online['previous_on_mean_latency_seconds'] == 100.5
    assert online['all_requests_both_models_resident'] and online['delivered'] == 1
    offline = next(s for s in summary if s['method'] == 'offline')
    assert offline['previous_on_rows'] == 0 and offline['delivered'] == 0
    assert json.loads((folder/'status.json').read_text())['rows'] == 2
    with (folder/'paired-results.csv').open(encoding='utf-8-sig') as f:
        assert len(list(csv.DictReader(f))) == 2


def test_cohort_and_order():
    assert len(list(rc.cohort(ITEM))) == rc.PER_ITEM == 14
    assert rc.order({'aime2025/test/0': 0, 'aime2025/test/9': 1, 'aime2025/test/1': 2}) == [
        'aime2025/test/9', 'aime2025/test/0', 'aime2025/test/1']
    with pytest.raises(RuntimeError):
        rc.order({'aime2025/test/0': 0})


def test_plan_matches_its_saved_json(tmp_path):
    p, signature = rc.plan('saved-fingerprint')
    path = tmp_path/'protocol.json'
    study.atomic_json(path, dict(plan=p, fingerprint=signature))
    assert study.read_json(path) == dict(plan=p, fingerprint=signature)
    assert signature == study.digest(study.read_json(path)['plan'])


def test_canary_rows_carry_over_after_the_plan_fix(tmp_path, models, monkeypatch):
    import admit_canary
    new, signature = rc.plan('orig')
    old_plan = dict(new, files={'review_continue.py': 'canary-code-hash'})
    old_sig = study.digest(old_plan)
    (tmp_path/'review_continue.py').write_bytes(Path(rc.__file__).read_bytes())
    monkeypatch.setattr(rc, 'ROOT', tmp_path)
    monkeypatch.setattr(rc.base, 'setup', lambda: (None, None, None, 'orig'))
    monkeypatch.setattr(rc, 'residency', lambda m: dict(both_resident=True, separate_devices=True, models={}))
    study.atomic_json(tmp_path/'protocol.json', dict(plan=old_plan, fingerprint=old_sig))
    canary = rc.ReviewStudy(tmp_path, tmp_path, {'aime2025': [ITEM]}, {'aime2025': CFG}, old_sig, (), models)
    first = None
    for i, (provider, method, level) in enumerate(rc.cohort(ITEM)):
        row = canary.receive(rc.PHASE, method, ITEM, provider, level, 'on', boundary(), study.cost(1, 1, 1),
                             'ref'+str(i), 'n')
        first = first or (row, (rc.PHASE, method, ITEM['id'], 17, provider, study.other(provider), level,
                                rc.ARM, 'ref0'))
    admit_canary.main()
    assert not (tmp_path/'protocol.json').exists() and (tmp_path/'protocol-canary.json').exists()
    fresh = rc.ReviewStudy(tmp_path, tmp_path, {'aime2025': [ITEM]}, {'aime2025': CFG}, signature, (), models)
    monkeypatch.setattr(study, 'solve', lambda *a, **k: pytest.fail('canary row ran again'))
    assert fresh.compact(fresh.store.read('results', first[1])) == first[0]
