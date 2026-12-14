"""CPU-only checks for gate_compare.py against the pinned 8fbd2d07 library (mock models, no GPU).

    URP_FOLLOWUP_LIBRARY=<8fbd2d07 checkout>/src python -m pytest -q -p no:cacheprovider review-1213/test_gate_compare.py
"""
import os

import pytest

if not os.environ.get('URP_FOLLOWUP_LIBRARY'):
    pytest.skip('needs the pinned 8fbd2d07 library in URP_FOLLOWUP_LIBRARY', allow_module_level=True)

import test_gate_run as tr
from test_gate_run import bench, models  # noqa: F401  (fixtures)

import gate_compare as cmp

SMALL, LARGE, AIME = tr.SMALL, tr.LARGE, tr.AIME
t, tg = tr.t, tr.tg


def saved_rows(cells, provider_right=()):
    """A saved row per cell: the receiver alone wrong, the plain continuation wrong unless the cell says so."""
    return {(c['item']['id'], c['provider'], c['method'], int(c['level'])):
            dict(tg.solo(1000.0, 99999, False), correct='False',
                 provider_solo_full_correct=str((c['provider'], c['method']) in provider_right))
            for c in cells}


def test_a_line_needs_the_solo_run_and_the_continuation_of_this_run(bench):
    old = saved_rows(bench.cells)
    made, left = cmp.lines(bench.store, AIME, bench.cells, old)
    assert made == [] and left == dict(no_prefix=1, not_generated_yet=5)
    tr.everything(bench)
    made, left = cmp.lines(bench.store, AIME, bench.cells, old)
    assert left == dict(no_prefix=1)
    assert [(l['direction'], l['cell'], l['seam'], l['screening']) for l in made] == [
        (SMALL+'->'+LARGE, 'online:16384', 'direct', 'cut'), (SMALL+'->'+LARGE, 'offline:100', 'direct', 'cut'),
        (SMALL+'->'+LARGE, 'online:8192', 'newline', 'keep'), (SMALL+'->'+LARGE, 'offline:50', 'direct', 'keep'),
        (LARGE+'->'+SMALL, 'offline:25', 'direct', 'keep')]
    first, plain = made[0], made[2]
    cut = next(s['res'] for s in bench.solved if s['model'] == LARGE and s['prefix'] == t.SCREENED)
    alone = next(s['res'] for s in bench.solved if s['model'] == LARGE and s['prefix'] == '')
    assert first['now'] == dict(correct=False, seconds=cut['seconds'],
                                tokens=cut['stages'][0]['generation']['output_tokens'])
    assert first['alone'] == dict(correct=False, seconds=alone['seconds'],
                                  tokens=alone['stages'][0]['generation']['output_tokens'])
    # a cut cell carries what its 정답 노출 전 continuation gave in the saved run; a kept cell reads the saved row
    assert first['saved'] == dict(correct=True, seconds=4.0,
                                  tokens=bench.cells[0]['screened_ref']['previous_receiver_output'])
    assert first['donor_seconds'] == 6.0 and plain['donor_seconds'] == 30.0
    assert plain['saved'] == dict(correct=False, seconds=1000.0 - 30.0, tokens=99999 - bench.cells[2]['point']['n'])
    assert first['provider_right'] is False and first['limit'] is False


def test_the_table_counts_each_group_and_compares_saved_with_the_same_lines(bench):
    tr.everything(bench)
    old = saved_rows(bench.cells, provider_right={(SMALL, 'online')})
    del old[(t.ITEM['id'], SMALL, 'offline', 50)]  # no saved row: the provider's solo record of this run decides
    made, _ = cmp.lines(bench.store, AIME, bench.cells, old)
    assert [l['provider_right'] for l in made] == [True, False, True, False, False]
    assert made[3]['saved'] is None
    out = cmp.table(made)
    ab = out[SMALL+'->'+LARGE]
    assert sorted(ab) == ['all', 'provider_right', 'provider_wrong', 'screening_cut', 'screening_keep',
                          'seam_direct', 'seam_newline']
    every = ab['all']
    assert (every['experiments'], every['prefixes'], every['with_saved_row']) == (4, 3, 3)
    assert (every['saved_right'], every['now_right_where_saved'], every['saved_right_now_wrong']) == (2, 0, 2)
    assert (every['now_right'], every['alone_right'], every['now_hit_the_limit']) == (0, 0, 0)
    assert (ab['provider_right']['experiments'], ab['provider_wrong']['experiments']) == (2, 2)
    assert (ab['seam_direct']['experiments'], ab['seam_newline']['experiments']) == (3, 1)
    assert (ab['screening_cut']['experiments'], ab['screening_cut']['saved_right']) == (2, 2)
    now = [l['donor_seconds'] + l['now']['seconds'] for l in made[:4]]
    assert every['mean_seconds_to_answer']['now'] == pytest.approx(sum(now)/4)
    assert every['mean_seconds_to_answer']['alone'] == pytest.approx(made[0]['alone']['seconds'])
    kept = [l for l in made[:4] if l['saved'] is not None]
    assert every['mean_receiver_tokens']['saved'] == pytest.approx(sum(l['saved']['tokens'] for l in kept)/3)
    assert out[LARGE+'->'+SMALL]['all']['experiments'] == 1


def test_counts_follow_the_answers():
    def line(saved, now, alone, limit=False):
        part = lambda right, tokens: dict(correct=right, seconds=10.0, tokens=tokens)
        return dict(direction='a->b', item='i', cell='offline:50', prefix=str((saved, now, alone, limit)),
                    seam='direct', screening='keep', provider_right=None, donor_seconds=5.0,
                    saved=None if saved is None else part(saved, 100), now=part(now, 200), alone=part(alone, 300),
                    limit=limit)
    made = [line(True, False, True), line(False, True, False), line(True, True, True), line(None, False, True, True)]
    out = cmp.table(made)['a->b']
    assert sorted(out) == ['all', 'provider_unknown', 'screening_keep', 'seam_direct']
    every = out['all']
    assert (every['experiments'], every['prefixes'], every['with_saved_row']) == (4, 4, 3)
    assert (every['now_right'], every['alone_right'], every['saved_right']) == (2, 3, 2)
    assert (every['now_right_where_saved'], every['alone_right_where_saved']) == (2, 2)
    assert (every['saved_right_now_wrong'], every['saved_wrong_now_right']) == (1, 1)
    assert (every['now_wrong_alone_right'], every['now_right_alone_wrong'], every['now_hit_the_limit']) == (2, 1, 1)
    assert every['mean_seconds_to_answer'] == dict(now=15.0, alone=10.0, saved=15.0)
    assert every['mean_receiver_tokens'] == dict(now=200.0, alone=300.0, saved=100.0)
