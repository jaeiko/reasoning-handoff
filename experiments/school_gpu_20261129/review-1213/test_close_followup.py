"""CPU-only checks for close_followup.py (mock models, no GPU); the rule itself is tested in test_close_replay.py."""
import os

import pytest

if not os.environ.get('URP_FOLLOWUP_LIBRARY'):
    pytest.skip('needs the pinned 8fbd2d07 library in URP_FOLLOWUP_LIBRARY', allow_module_level=True)

import close_followup as cf
import test_followup_run as tf
from test_close_replay import STOP
from test_followup_run import lab  # noqa: F401  (fixture)
from test_gate_run import models  # noqa: F401  (fixture)
from test_steps_run import desk  # noqa: F401  (fixture)

fr, gr = cf.fr, cf.gr
SMALL, LARGE, ITEM = tf.SMALL, tf.LARGE, tf.ITEM
CAPS = (20, 40, 9999)
OWN = ' It holds, so <answer>B</answer>'


def ended(rec, tok):
    return dict(rec, status='quality_failure', termination='incomplete', predicted=None, correct=False,
                text=OWN + STOP, output_tokens=len(tok.encode(OWN, add_special_tokens=False)) + 1)


def made(lab, role, model=LARGE):  # noqa: F811
    return cf.rows_of(lab.mine[model], role)


def test_every_kind_of_request_is_rebuilt_from_its_source(lab):  # noqa: F811
    for task in ('alone', 'provider'):
        for m in (SMALL, LARGE):
            tf.go(lab, m, task)
    for task in ('self', 'steps', 'reviewed', 'judge'):
        assert tf.go(lab, LARGE, task)['failures'] == []
    sources = {r['record_digest']: r for m in (SMALL, LARGE) for role in ('alone', 'provider') for r in made(lab, role, m)}
    m, seams = lab.models[LARGE], set()
    rows = made(lab, 'reviewed') + made(lab, 'continued')
    assert {(r['provider'], r.get('step') is None) for r in rows} == {(SMALL, True), (SMALL, False), (LARGE, False)}
    for rec in rows:
        r = cf.rebuild(ended(rec, m.tokenizer), sources[rec['provider_record']], ITEM, m.tokenizer, m.spec, {STOP}, CAPS)
        assert gr.rs.sha_text(r['planned'][:-len(OWN)]) == rec['prompt_sha'] and r['planned'].endswith(r['prefix'])
        seams.add(rec['seam'])
    assert seams == {'direct', 'newline'}
    rec = ended(rows[0], m.tokenizer)
    for broken in (dict(rec, prefix_sha='0' * 64), dict(rec, prompt_sha='0' * 64), dict(rec, provider_record='x')):
        with pytest.raises(RuntimeError):
            cf.rebuild(broken, sources[rows[0]['provider_record']], ITEM, m.tokenizer, m.spec, {STOP}, CAPS)


def test_the_counts_keep_steps_cuts_and_directions_apart():
    base = dict(sent=True, status='quality_failure', termination='incomplete', text=OWN + STOP, predicted=None,
                correct=False, dataset='gpqa', gold='B', receiver=LARGE, key=['reviewed'])
    step = dict(base, provider=LARGE, step=3, record_digest='a')
    cut = dict(base, provider=SMALL, step=None, cells=['online:20', 'offline:25'], record_digest='b')
    s = cf.summary([step, cut], {'a': dict(correct=True)})
    assert s[f'reviewed steps|{LARGE}>{LARGE}|gpqa|step 3'] == dict(n=1, rule=0, closed=1, plain=1, ended=1, missing=0)
    assert s[f'reviewed cuts|{SMALL}>{LARGE}|gpqa|offline:25']['missing'] == 1
