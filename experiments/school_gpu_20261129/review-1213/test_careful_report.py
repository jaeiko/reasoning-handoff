"""CPU-only checks for careful_report.py against the pinned 8fbd2d07 library (mock models, no GPU).

    URP_FOLLOWUP_LIBRARY=<8fbd2d07 checkout>/src python -m pytest -q -p no:cacheprovider review-1213/test_careful_report.py
"""
import os

import pytest

if not os.environ.get('URP_FOLLOWUP_LIBRARY'):
    pytest.skip('needs the pinned 8fbd2d07 library in URP_FOLLOWUP_LIBRARY', allow_module_level=True)

import test_careful_run as tc
import test_gate_compare as tcmp
import test_gate_run as tr
from test_careful_run import desk  # noqa: F401  (fixture)
from test_gate_run import bench, models  # noqa: F401  (fixtures)

import careful_report as crep

cr, gr, rs, study = crep.cr, crep.gr, crep.rs, crep.study
SMALL, LARGE, AIME, CFG = tr.SMALL, tr.LARGE, tr.AIME, tr.CFG
t = tr.t


def test_a_line_needs_the_reviewed_record_and_takes_the_rest_where_it_is(desk):
    old = tcmp.saved_rows(desk.cells, provider_right={(SMALL, 'online')})
    made, left = crep.lines(desk.reviewed, desk.store, AIME, desk.cells, old, 'user')
    assert made == [] and left == dict(no_prefix=1, not_generated_yet=5)
    tc.go(desk, LARGE, tasks=('reviewed',))
    made, left = crep.lines(desk.reviewed, desk.store, AIME, desk.cells, old, 'user')
    assert left == dict(no_prefix=1, not_generated_yet=1) and len(made) == 4
    assert [(l['cell'], l['received'], l['screening'], l['provider_right']) for l in made] == [
        ('online:16384', 'direct', 'cut', True), ('offline:100', 'direct', 'cut', False),
        ('online:8192', 'newline', 'keep', True), ('offline:50', 'direct', 'keep', False)]
    first = made[0]
    res = desk.solved[0]['res']
    assert desk.solved[0]['prefix'] == t.SCREENED + cr.CUES['user'][SMALL]
    assert first['reviewed'] == dict(correct=False, seconds=res['seconds'],
                                     tokens=res['stages'][0]['generation']['output_tokens'])
    assert first['plain'] is None and first['alone'] is None  # gate_run.py's records are not there yet
    assert first['saved'] == dict(correct=True, seconds=4.0,
                                  tokens=desk.cells[0]['screened_ref']['previous_receiver_output'])
    assert first['donor_seconds'] == 6.0 and first['added_tokens'] == len(res['additional_trace']['ids'])
    tr.everything(desk)  # gate_run.py: the solo run and the plain continuation of every prefix
    made, _ = crep.lines(desk.reviewed, desk.store, AIME, desk.cells, old, 'user')
    plain = next(s['res'] for s in desk.solved if s['model'] == LARGE and s['prefix'] == t.SCREENED)
    alone = next(s['res'] for s in desk.solved if s['model'] == LARGE and s['prefix'] == '')
    assert made[0]['plain'] == dict(correct=False, seconds=plain['seconds'],
                                    tokens=plain['stages'][0]['generation']['output_tokens'])
    assert made[0]['alone'] == dict(correct=False, seconds=alone['seconds'],
                                    tokens=alone['stages'][0]['generation']['output_tokens'])
    del old[(t.ITEM['id'], SMALL, 'offline', 50)]  # no saved row: the provider's solo record decides
    made, _ = crep.lines(desk.reviewed, desk.store, AIME, desk.cells, old, 'user')
    assert made[3]['saved'] is None and made[3]['provider_right'] is False
    out = crep.table(made)[SMALL+'->'+LARGE]
    assert sorted(out) == ['all', 'provider_right', 'provider_wrong']
    assert (out['all']['experiments'], out['all']['prefixes'], out['all']['with_saved']) == (4, 3, 3)
    assert (out['all']['with_plain'], out['all']['with_alone'], out['all']['saved_right']) == (4, 4, 2)
    assert out['all']['saved_right_reviewed_wrong'] == 2 and out['provider_right']['experiments'] == 2


def test_counts_keep_to_the_lines_that_have_both_sides():
    def part(right, tokens):
        return None if right is None else dict(correct=right, seconds=10.0, tokens=tokens)

    def line(reviewed, plain, alone, saved=None, added=500, limit=False):
        return dict(direction='a->b', item='i', cell='offline:50', prefix=str((reviewed, plain, alone, saved, added)),
                    received='direct', screening='keep', provider_right=False, donor_seconds=5.0,
                    reviewed=part(reviewed, 400), plain=part(plain, 200), alone=part(alone, 300),
                    saved=part(saved, 100), limit=limit, added_tokens=added)
    made = [line(True, False, True, True), line(False, True, True), line(True, None, False),
            line(False, None, None, added=3, limit=True)]
    every = crep.table(made)['a->b']['all']
    assert (every['experiments'], every['prefixes'], every['reviewed_right']) == (4, 4, 2)
    assert (every['no_reasoning_added'], every['reviewed_hit_the_limit']) == (1, 1)
    assert (every['with_plain'], every['plain_right'], every['reviewed_right_where_plain']) == (2, 1, 1)
    assert (every['plain_right_reviewed_wrong'], every['plain_wrong_reviewed_right']) == (1, 1)
    assert (every['with_alone'], every['alone_right'], every['reviewed_right_where_alone']) == (3, 2, 2)
    assert (every['alone_right_reviewed_wrong'], every['alone_wrong_reviewed_right']) == (1, 1)
    assert (every['with_saved'], every['saved_right'], every['reviewed_right_where_saved']) == (1, 1, 1)
    assert every['mean_seconds_to_answer'] == dict(reviewed=15.0, plain=15.0, alone=10.0, saved=15.0)
    assert every['mean_receiver_tokens'] == dict(reviewed=400.0, plain=200.0, alone=300.0, saved=100.0)
    assert sorted(crep.table(made)['a->b']) == ['all', 'provider_wrong']


def test_progress_and_look_read_both_stores(desk):
    assert crep.progress(desk.reviewed, desk.store, AIME, desk.cells, 'user')[LARGE] == dict(
        items=1, prefixes=3, alone=0, reviewed=0)
    tc.go(desk, LARGE)
    assert crep.progress(desk.reviewed, desk.store, AIME, desk.cells, 'user') == {
        SMALL: dict(items=1, prefixes=1, alone=0, reviewed=0), LARGE: dict(items=1, prefixes=3, alone=1, reviewed=3)}
    seen = crep.look(desk.reviewed, desk.store, AIME, desk.cells, LARGE, t.ITEM['id'], 'user', width=10)
    assert seen['alone']['sent'] and seen['cue'] == 'user' and len(seen['prefixes']) == 3
    first = seen['prefixes'][0]
    assert first['cells'] == ['online:16384', 'offline:100'] and first['screening'] == 'cut'
    assert first['prefix_ends'] == t.SCREENED[-10:] and first['received'] == 'direct'
    assert first['reviewed']['sent'] and first['plain'] is None
    assert seen['prefixes'][1]['received'] == 'newline'
