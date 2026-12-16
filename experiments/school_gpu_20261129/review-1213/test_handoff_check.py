"""CPU-only checks for handoff_check.py against the pinned 8fbd2d07 library (mock models, no GPU).

    URP_FOLLOWUP_LIBRARY=<8fbd2d07 checkout>/src python -m pytest -q -p no:cacheprovider review-1213/test_handoff_check.py
"""
import os

import pytest

if not os.environ.get('URP_FOLLOWUP_LIBRARY'):
    pytest.skip('needs the pinned 8fbd2d07 library in URP_FOLLOWUP_LIBRARY', allow_module_level=True)

import test_careful_run as tc
import test_gate_run as tr
from test_careful_run import desk  # noqa: F401  (fixture)
from test_gate_run import bench, models  # noqa: F401  (fixtures)

import handoff_check as hc

gr, cr, study = hc.gr, hc.cr, hc.study
SMALL, LARGE, AIME = tr.SMALL, tr.LARGE, tr.AIME


def test_thinking_open_needs_one_open_think_and_no_close():
    assert hc.thinking_open('<|im_start|>assistant\n<think>\nSo far')
    assert not hc.thinking_open('<|im_start|>assistant\n<think>\n\n</think>\n\nSo far')
    assert not hc.thinking_open('<think>\na<think>\nb')


def kinds_of(desk):
    def reader(m, role):
        if role == 'alone':
            return lambda i, s: desk.store[m].read('alone', gr.keys_of(AIME, i, m)['alone'])
        return lambda i, s: desk.store[m].read('continued', gr.keys_of(AIME, i, m, s)['continued'])
    return {'alone': (LARGE, reader(LARGE, 'alone'), ''), 'continued': (LARGE, reader(LARGE, 'continued'), ''),
            'reviewed': (LARGE, lambda i, s: desk.reviewed[LARGE].read(cr.key_of('user', AIME, i, LARGE, s)),
                         cr.CUES['user'][SMALL])}


def test_every_receiver_request_is_rebuilt_and_thinks(desk):
    tokenizers = {m: desk.models[m].tokenizer for m in study.MODEL_KEYS}
    empty, _ = hc.receiver_side(tokenizers, kinds_of(desk), desk.cells, AIME)
    assert empty['continued'] == dict(not_generated=3) and empty['alone'] == dict(not_generated=1)
    tr.everything(desk)
    tc.go(desk, LARGE)
    got, examples = hc.receiver_side(tokenizers, kinds_of(desk), desk.cells, AIME)
    for name, n in (('alone', 1), ('continued', 3), ('reviewed', 3)):
        t = got[name]
        assert t['records'] == n and t['request_is_the_one_recorded'] == n and t['receiver_thinking_on'] == n
        assert t['request_ends_with_the_received_text'] == n and t.get('not_generated', 0) == 0
    assert examples['continued']['opening'].endswith(tr.t.SCREENED[:60 - len('<think>\n')])
    assert set(examples) == {'continued', 'reviewed'}  # the solo run receives no text
    # a record whose request was another one is caught
    key = gr.keys_of(AIME, tr.t.ITEM['id'], LARGE, hc.rs.sha_text('Half of a line of'))['continued']
    row = desk.store[LARGE].read('continued', key)
    desk.store[LARGE].save('continued', key, dict({k: v for k, v in row.items() if k != 'record_digest'},
                                                   prompt_sha='0' * 64))
    again, _ = hc.receiver_side(tokenizers, {'continued': kinds_of(desk)['continued']}, desk.cells, AIME)
    assert again['continued']['request_is_the_one_recorded'] == 2
