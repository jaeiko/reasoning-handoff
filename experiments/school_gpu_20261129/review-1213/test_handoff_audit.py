"""CPU-only checks for handoff_audit.py against the pinned 8fbd2d07 library (mock models, no GPU).

    URP_FOLLOWUP_LIBRARY=<8fbd2d07 checkout>/src python -m pytest -q -p no:cacheprovider review-1213/test_handoff_audit.py
"""
import json
import os

import pytest

if not os.environ.get('URP_FOLLOWUP_LIBRARY'):
    pytest.skip('needs the pinned 8fbd2d07 library in URP_FOLLOWUP_LIBRARY', allow_module_level=True)

import test_careful_run as tc
import test_gate_run as tr
from test_careful_run import desk  # noqa: F401  (fixture)
from test_gate_run import bench, models  # noqa: F401  (fixtures)

import handoff_audit as ha

gr, cr, study = ha.gr, ha.cr, ha.study
SMALL, LARGE, AIME, MMLU = tr.SMALL, tr.LARGE, tr.AIME, ha.MMLU


def test_the_answer_a_reasoning_states_near_its_end():
    assert ha.stated(AIME, 'so x = 3.\n\nSo the answer is 081.') == '81'
    assert ha.stated(AIME, 'Thus \\boxed{50}. Wait, the answer is 49') == '49'
    assert ha.stated(AIME, 'We still need the area of the triangle') is None
    assert ha.stated(MMLU, 'Option D seems wrong. So the answer is (J).') == 'J'
    assert ha.stated(MMLU, 'So the answer should be B') == 'B'
    assert ha.stated(MMLU, 'Comparing the options, A and C differ') is None
    assert ha.same(AIME, '081', 81) and not ha.same(AIME, None, '81') and ha.same(MMLU, 'b', 'B')


def test_what_the_receiver_writes_is_read_for_doubt_and_restart():
    b = ha.behaviour(dict(text='Looks fine. Wait, there is a mistake here. Let me start over from scratch.'))
    assert b['doubt_words'] == 1 and b['says_restart'] and 0 < b['first_doubt_at'] < 1
    assert ha.behaviour(dict(text='So it continues.')) == dict(doubt_words=0, first_doubt_at=None, says_restart=False)


class Saved:
    """The provider's full solo run of every item: answer 81 (right) for the small model, 7 for the large one."""

    def __init__(self, whole):
        self.store, self.whole = self, whole

    def read(self, kind, key):
        assert kind == 'sources'
        right = SMALL in key
        return dict(status='completed', solo_evaluation=dict(answer='81' if right else '7', correct=right),
                    cuts={'100': dict(text=self.whole)})


def test_one_line_per_experiment_and_the_summary(desk, tmp_path):
    reviewed = desk.reviewed
    made, left = ha.lines(Saved(''), desk.store, reviewed, AIME, desk.cells)
    assert made == [] and left == {'no_prefix': 1, 'not_generated qwen3_8b reviewed': 4,
                                   'not_generated qwen3_4b continued': 1, 'not_generated qwen3_4b reviewed': 1}
    tr.everything(desk)
    tc.go(desk, LARGE)
    made, left = ha.lines(Saved(tr.t.SCREENED + ' and more'), desk.store, reviewed, AIME, desk.cells)
    assert left == {'no_prefix': 1, 'not_generated qwen3_4b reviewed': 1} and len(made) == 5
    tc.go(desk, SMALL)
    made, left = ha.lines(Saved(tr.t.SCREENED + ' and more'), desk.store, reviewed, AIME, desk.cells)
    assert left == dict(no_prefix=1) and len(made) == 6
    kinds = [(l['direction'], l['kind']) for l in made]
    assert kinds.count((SMALL+'->'+LARGE, 'reviewed')) == 4
    assert kinds.count((LARGE+'->'+SMALL, 'continued')) == 1 and kinds.count((LARGE+'->'+SMALL, 'reviewed')) == 1
    for l in made:
        assert l['item'] == 9 and l['trace']['correct'] == (l['direction'].startswith(SMALL))
        assert l['follows_trace'] == ha.same(AIME, l['receiver']['predicted'], l['trace']['predicted'])
        assert l['alone'] is not None and l['provider_alone'] is not None
        assert (l['plain'] is not None) == (l['kind'] == 'reviewed')
    assert made[0]['same_trace'] is True
    path = tmp_path/'lines.json'
    path.write_text(''.join(json.dumps(l) + '\n' for l in made) + json.dumps(dict(left_out=left)) + '\n')
    again = ha.read_lines(path)
    assert again == json.loads(json.dumps(made))
    s = ha.summary(again)
    assert set(s) == {AIME + ' ' + SMALL + '->' + LARGE + ' reviewed', AIME + ' ' + LARGE + '->' + SMALL + ' continued',
                      AIME + ' ' + LARGE + '->' + SMALL + ' reviewed'}
    mine = s[AIME + ' ' + SMALL + '->' + LARGE + ' reviewed']
    assert mine['experiments'] == 4 and sum(mine['cases'].values()) == 4
    assert sum(mine['against_alone'].values()) == 4 and sum(p['n'] for p in mine['points'].values()) == 4
    assert all(k.startswith('trace_right') for k in mine['cases'])
    solo = ha.overlap(again)
    assert list(solo) == [AIME] and sum(solo[AIME].values()) == 1 and 'missing' not in solo[AIME]
