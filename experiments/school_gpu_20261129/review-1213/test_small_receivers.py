"""CPU-only checks for small_receivers.py against the pinned 8fbd2d07 library (mock models, no GPU).

    URP_FOLLOWUP_LIBRARY=<8fbd2d07 checkout>/src python -m pytest -q -p no:cacheprovider review-1213/test_small_receivers.py
"""
import contextlib
import os

import numpy as np
import pytest

if not os.environ.get('URP_FOLLOWUP_LIBRARY'):
    pytest.skip('needs the pinned 8fbd2d07 library in URP_FOLLOWUP_LIBRARY', allow_module_level=True)

import small_receivers as sm
import test_steps_run as ts
from handoff.backend import MockBackend
from test_gate_run import models  # noqa: F401  (fixture)
from test_steps_run import desk  # noqa: F401  (fixture)

fr, sr, cl, cr, study, ctl = sm.fr, sm.sr, sm.cl, sm.cr, sm.study, sm.ctl
TINY, BIG = 'qwen3_0_6b', sm.PROVIDER
ITEM = dict(id='mmlupro/validation/7', dataset='mmlupro', answer='B', kind='choice',
            question='Which one?\n(A) red\n(B) blue\n(C) green\n(D) white')
CFG = dict(ts.CFG, mmlupro=next(iter(ts.CFG.values())))
STOP = '<|im_end|>'


@pytest.fixture
def lab(desk):  # noqa: F811
    """The 8B's ten-step run is saved; the small receiver is a third mock model."""
    desk.texts[TINY] = ts.steps()
    desk.models[TINY] = MockBackend(sm.spec_of(TINY))
    desk.mine = fr.Records(desk.root/TINY, 'small-fp')
    desk.mine.root.mkdir()
    source = sr.provider_run(desk.models, CFG, ITEM, BIG)
    desk.store[BIG].save('provider', sr.provider_key('mmlupro', ITEM['id'], BIG), source)
    desk.solved.clear()
    return desk


def go(lab, stage):
    done = sm.work(lab.mine, lab.store[BIG], lab.models, CFG, [ITEM], TINY, stage)
    assert done['failures'] == []
    return done


def sent(lab):
    return [(s['model'], s['res']['stages'][0]) for s in lab.solved]


def test_the_steps_are_those_of_the_8b_with_its_cue(lab):
    assert go(lab, 'steps')['generated'] == dict(reviewed=4, immediate=4)
    made = sent(lab)
    assert {m for m, _ in made} == {TINY}
    run8 = lab.store[BIG].read('provider', sr.provider_key('mmlupro', ITEM['id'], BIG))
    points = sm.points_of(run8, lab.models[TINY].tokenizer, ITEM)
    assert [p['step'] for p in points] == [1, 3, 5, 7]
    for p, (_, rev), (_, now) in zip(points, made[::2], made[1::2]):
        assert rev['prompt'].endswith('<think>\n' + p['text'] + cr.CUES['user'][BIG])
        assert p['text'] in now['prompt'] and now['prompt'].endswith(ctl.STOP_INSTRUCTION + '\n</think>\n\n')
    assert go(lab, 'steps')['generated'] == {} and len(lab.solved) == 8


def test_the_retry_changes_the_seed_only_and_the_seed_is_put_back(lab):
    go(lab, 'alone')
    go(lab, 'retry')
    (_, one), (_, two) = sent(lab)
    assert one['prompt'] == two['prompt'] and one['seed'] == study.case_seed(17, ITEM['id'], TINY)
    assert two['seed'] == study.case_seed(29, ITEM['id'], TINY) != one['seed']
    assert lab.mine.read('retry', fr.key_of('retry', ITEM, TINY))['seed'] == 29


def test_ten_steps_and_the_answer_at_once_are_the_receivers_own(lab):
    assert go(lab, 'ten')['generated'] == dict(provider=1) and go(lab, 'direct')['generated'] == dict(direct=1)
    (a, ten), (b, now) = sent(lab)
    assert a == b == TINY and sr.SYSTEM in ten['prompt'] and sr.SYSTEM not in now['prompt']


def test_a_missing_step_is_counted(lab):
    lab.store[BIG] = sr.Records(lab.root/'empty', 'x')
    assert go(lab, 'steps')['skipped'] == {f'no step {s}': 1 for s in sm.STEPS}


@pytest.mark.parametrize('stage', ['alone', 'retry', 'steps'])
def test_a_thinking_that_ended_the_message_is_closed_by_one_rule(lab, monkeypatch, stage):
    own, real_generate = ' It holds, so <answer>B</answer>', MockBackend.generate
    monkeypatch.setattr(cl, 'stops_of', lambda tokenizer: {STOP})

    class Closer(cl.ThinkCloser):  # the mock tokenizer has no single '</think>' token
        def __init__(self, tokenizer):
            self.end_id, self.prefix_size, self.forced = 0, None, 0
    monkeypatch.setattr(cl, 'ThinkCloser', Closer)
    inside = []

    def ended(rec):  # the record as the solver leaves it when the message ends in the thinking
        n = len(lab.models[TINY].tokenizer.encode(own)) + 1
        return dict(rec, status='quality_failure', termination='incomplete', predicted=None, correct=False,
                    text=own + STOP, output_tokens=n)
    for name in ('alone', 'reviewed'):
        made = getattr(fr, name)
        monkeypatch.setattr(fr, name, lambda *a, made=made: ended(made(*a)))

    @contextlib.contextmanager
    def closing(model, closer):
        closer.prefix_size = 0
        closer(np.zeros((1, 0), dtype=int), np.zeros((1, 2000)))

        def generate(self, prompt, max_new, seed, *args, **kwargs):
            inside.append((prompt, seed))
            out = real_generate(self, prompt, max_new, seed, *args, **kwargs)
            raw = out['raw_text'].replace(ts.MOCK_TRACE, '')
            ids = self.tokenizer.encode(raw)
            return dict(out, ids=ids, raw_text=raw, text=raw, output_tokens=len(ids),
                        bounded_thinking=dict(out['bounded_thinking'], trace_tokens=0, termination='natural'))
        monkeypatch.setattr(MockBackend, 'generate', generate)
        try:
            yield
        finally:
            monkeypatch.setattr(MockBackend, 'generate', real_generate)
    monkeypatch.setattr(sr, 'force_steps', closing)
    done = go(lab, stage)
    assert done['generated']['closed'] == len(inside) == (4 if stage == 'steps' else 1)
    asked = [s['prompt'] for _, s in sent(lab) if s['prompt'].endswith(own)]
    assert asked == [p for p, _ in inside] and all(p.count(own) == 1 for p in asked)
    assert {s for _, s in inside} == {study.case_seed(29 if stage == 'retry' else 17, ITEM['id'], TINY)}
    if stage != 'steps':
        key = fr.key_of(stage, ITEM, TINY)
        rec, closed = lab.mine.read(stage, key), lab.mine.read('closed', sm.closed_key(key))
        assert closed['completes'] == rec['record_digest']
        assert sm.outcome(rec, closed, 2)[1] == 2 * (rec['output_tokens'] + closed['output_tokens'])


def rows(right, cost, n=10):
    return {i: (i < right, cost, cost) for i in range(n)}


def test_the_handoff_meets_the_best_method_that_is_not_dearer():
    others = {'cheap': rows(4, 1), 'same': rows(6, 5), 'dear': rows(10, 9)}
    c = sm.compare(rows(8, 5), others)
    assert (c['best'], c['best_right'], c['net'], c['gained'], c['lost'], c['n']) == ('same', 6, 2, 2, 0, 10)
    assert sm.compare(rows(8, 5), dict(cheap=rows(4, 1, n=6)))['n'] == 6
    assert sm.compare(rows(8, 5), dict(dear=rows(9, 9)))['best'] is None


def test_the_rule_needs_the_margin_and_three_steps():
    def nets(*v):
        return {s: dict(net=n) for s, n in zip(sm.STEPS, v)}
    assert sm.promises(nets(3, 3, 3, 3)) and sm.promises(nets(6, 4, 3, -1))
    assert not sm.promises(nets(12, 1, 0, 0)) and not sm.promises(nets(3, 3, 3, 2))
    assert sm.promises(nets(3, 3, 3)) is None


def test_the_report_counts_what_the_trial_saved(lab):
    for stage in sm.STAGES:
        go(lab, stage)
    own, handoff, at_once = sm.of_receiver(lab.mine, lab.store[BIG], [ITEM], TINY, lab.models[TINY].tokenizer)
    assert all(len(r) == 1 for r in (*own.values(), *handoff.values(), *at_once.values()))
    rec = lab.store[BIG].read('provider', sr.provider_key('mmlupro', ITEM['id'], BIG))
    tokens = {s['step']: s['tokens'] for s in rec['steps']}
    for s in sm.STEPS:  # the 8B's tokens up to the step are paid at the 8B's weight
        assert handoff[s][ITEM['id']][1] > study.MODELS[BIG].parameters * tokens[s]
