"""CPU-only checks for steps_run.py against the pinned 8fbd2d07 library (mock models, no GPU).

    URP_FOLLOWUP_LIBRARY=<8fbd2d07 checkout>/src python -m pytest -q -p no:cacheprovider review-1213/test_steps_run.py
"""
import os

import pytest

if not os.environ.get('URP_FOLLOWUP_LIBRARY'):
    pytest.skip('needs the pinned 8fbd2d07 library in URP_FOLLOWUP_LIBRARY', allow_module_level=True)

import steps_run as sr
import test_gate_run as tr
from test_gate_run import models  # noqa: F401  (fixture)

from handoff.backend import MockBackend

gr, study, boundaries, cr = sr.gr, sr.study, sr.boundaries, sr.cr
SMALL, LARGE, AIME = tr.SMALL, tr.LARGE, tr.AIME
ITEM = tr.t.ITEM  # AIME item, official answer 81
CFG = tr.CFG
MOCK_TRACE = 'First compare the stated facts.\n\nThen check the alternatives.\n\nConclude.'


def steps(answer_at=None, broken_at=None):
    out = []
    for n in range(1, 11):
        body = 'so x = 81' if n == answer_at else f'work on part {chr(96 + n)}'
        opening = f'Step {n}: ' if n != broken_at else f'Step {n}: a first try\nStep {n}: '
        out.append(f'{opening}{body}\n[END STEP {n}]\n')
    return ''.join(out) + 'Done.'


class Clock:
    def __init__(self):
        self.ticks_us = []


@pytest.fixture
def desk(tmp_path, models, monkeypatch):  # noqa: F811
    """Mock models whose ten-step requests write `texts[model]`; every solved request is listed."""
    monkeypatch.setattr(gr.rc, 'residency', lambda m: dict(models=sorted(m)))
    monkeypatch.setattr(sr, 'close_ids', lambda tokenizer: {ord(']')})
    monkeypatch.setattr(sr, 'make_clock', lambda model: Clock())
    texts = {SMALL: steps(), LARGE: steps()}
    real_generate, real_solve = MockBackend.generate, study.solve

    def generate(self, prompt, *args, **kwargs):
        out = real_generate(self, prompt, *args, **kwargs)
        if boundaries.STEP_REQUEST not in prompt:
            return out
        raw = out['raw_text'].replace(MOCK_TRACE, texts[self.spec.key])
        ids = self.tokenizer.encode(raw)
        out = dict(out, ids=ids, raw_text=raw, text=raw, output_tokens=len(ids))
        if out.get('bounded_thinking'):
            out['bounded_thinking'] = dict(out['bounded_thinking'],
                                           trace_tokens=len(self.tokenizer.encode(texts[self.spec.key])))
        return out
    monkeypatch.setattr(MockBackend, 'generate', generate)
    solved = []

    def solve(model, item, cfg, budget, prefix='', clock=None):
        res = real_solve(model, item, cfg, budget, prefix)
        if clock is not None:
            clock.ticks_us[:] = [1000 * (i + 1) for i in range(res['stages'][0]['generation']['output_tokens'])]
        solved.append(dict(model=model.spec.key, prefix=prefix, timed=clock is not None, res=res))
        return res
    monkeypatch.setattr(study, 'solve', solve)

    class Desk:
        pass
    d = Desk()
    d.store = {m: sr.Records(tmp_path/'steps'/m, 'steps-fp') for m in study.MODEL_KEYS}
    for m in study.MODEL_KEYS:
        (tmp_path/'steps'/m).mkdir(parents=True)
    d.models, d.texts, d.solved, d.root = models, texts, solved, tmp_path/'steps'
    return d


def go(desk, model, tasks, items=(ITEM,), only=None):
    return sr.work(desk.store[model], desk.store[sr.other(model)], desk.models, CFG, AIME, list(items), model,
                   only, None, tasks)


def test_find_steps_is_the_live_detector_replayed(models):  # noqa: F811
    tok = models[SMALL].tokenizer
    ids = tok.encode(steps())
    closing = {ord(']')}
    detector, live = boundaries.StepBoundaries(), []
    for k in range(1, len(ids) + 1):  # what boundaries.TokenClock does after each token
        if ids[k - 1] in closing:
            s = detector.check(tok.decode(ids[:k]))
            if s is not None:
                live.append((s, k))
                if s == 10:
                    break
    sr_close = sr.close_ids
    try:
        sr.close_ids = lambda t: closing
        found, errors = sr.find_steps(ids, tok)
    finally:
        sr.close_ids = sr_close
    assert found == live and [s for s, _ in found] == list(range(1, 11)) and errors == []
    for s, k in found:
        assert tok.decode(ids[:k]).endswith(f'[END STEP {s}]')


def test_a_broken_step_stops_the_handover_of_later_steps(desk, models):  # noqa: F811
    tok = models[SMALL].tokenizer
    found, errors = sr.find_steps(tok.encode(steps(broken_at=4)), tok)
    assert [s for s, _ in found] == [1, 2, 3] and errors and errors[0][0] == 4


def test_the_provider_finishes_its_answer_and_every_token_is_timed(desk):
    pinned = gr.ctl.think_prompt
    done = go(desk, SMALL, ('provider',))
    assert done['generated'] == dict(provider=1) and done['failures'] == []
    assert gr.ctl.think_prompt is pinned  # the solver's prompt is put back
    run = desk.solved[0]
    prompt = run['res']['stages'][0]['prompt']
    assert run['timed'] and run['prefix'] == '' and prompt.endswith(boundaries.STEP_REQUEST + '<|im_end|>\n'
                                                                    '<|im_start|>assistant\n<think>\n')
    row = desk.store[SMALL].read('provider', sr.provider_key(AIME, ITEM['id'], SMALL))
    gen = run['res']['stages'][0]['generation']
    assert row['sent'] and row['predicted'] is not None and row['status'] == run['res']['status']
    assert len(row['token_us']) == gen['output_tokens'] and row['ids'] == gen['ids'][:row['trace_tokens']]
    assert [s['step'] for s in row['steps']] == list(range(1, 11)) and row['format_errors'] == []
    assert all(s['seconds'] == row['token_us'][s['tokens'] - 1] / 1e6 for s in row['steps'])
    assert row['prompt_sha'] == gr.rs.sha_text(prompt)
    assert go(desk, SMALL, ('provider',))['generated'] == {}  # records are kept


def test_each_step_of_the_other_model_is_reviewed_with_its_cue(desk):
    go(desk, SMALL, ('provider',))
    done = go(desk, LARGE, ('reviewed',))
    assert done['generated'] == dict(reviewed=10) and done['screened'] == dict(keep=10) and done['waiting'] == []
    cue = cr.CUES['user'][SMALL]  # the 8B receives reasoning of the 4B
    source = desk.store[SMALL].read('provider', sr.provider_key(AIME, ITEM['id'], SMALL))
    received = desk.solved[1:]
    assert [r['model'] for r in received] == [LARGE] * 10
    for n, r in enumerate(received, 1):
        text = desk.models[SMALL].tokenizer.decode(source['ids'][:source['steps'][n - 1]['tokens']])
        assert text.endswith(f'[END STEP {n}]') and r['prefix'] == text + cue
        prompt = r['res']['stages'][0]['prompt']
        assert boundaries.STEP_REQUEST not in prompt and prompt.endswith('<think>\n' + text + cue)
    row = desk.store[LARGE].read('reviewed', sr.reviewed_key(AIME, ITEM['id'], LARGE, 3, gr.rs.sha_text(
        desk.models[SMALL].tokenizer.decode(source['ids'][:source['steps'][2]['tokens']]))))
    assert row['provider'] == SMALL and row['step'] == 3 and row['seam'] == 'direct' and row['cue'] == 'user'
    assert row['provider_seconds'] == source['steps'][2]['seconds'] and row['provider_record'] == source['record_digest']
    assert go(desk, LARGE, ('reviewed',))['generated'] == {}


def test_aime_steps_that_hold_the_answer_are_not_handed_over(desk):
    desk.texts[LARGE] = steps(answer_at=6)
    go(desk, LARGE, ('provider',))
    done = go(desk, SMALL, ('reviewed',))
    assert done['screened'] == dict(keep=5, exposed=5) and done['generated'] == dict(reviewed=5)
    assert all('81' not in r['prefix'].split('Before continuing')[0] for r in desk.solved[1:])
    assert desk.solved[-1]['prefix'].endswith(cr.CUES['user'][LARGE])


def test_mmlu_hands_over_every_step_and_keeps_the_flags(models):  # noqa: F811
    tok = models[SMALL].tokenizer
    item = dict(id='mmlupro/validation/3', dataset='mmlupro', kind='choice', question='Pick.\n(A) one\n(B) two',
                answer='B')
    text = ''.join(f'Step {n}: the answer is (B)\n[END STEP {n}]\n' for n in range(1, 3))
    ids = tok.encode(text)
    row = dict(ids=ids, steps=[dict(step=1, tokens=len(tok.encode(text.split('\n[END STEP 1]')[0] + '\n[END STEP 1]')),
                                    seconds=0.5)])
    (p,) = sr.points(row, tok, item)
    assert p['action'] == 'keep' and p['gold_selection'] and p['text'].endswith('[END STEP 1]')


def test_reviewed_waits_for_the_other_provider(desk):
    done = go(desk, LARGE, ('reviewed',))
    assert done['waiting'] == [ITEM['id']] and done['generated'] == {}
    assert not sr.providers_done(desk.root/SMALL, [AIME])
    gr.study.atomic_json(desk.root/SMALL/'providers-done.json', dict(datasets=[AIME], only=None))
    assert sr.providers_done(desk.root/SMALL, [AIME]) and not sr.providers_done(desk.root/SMALL, [AIME, 'mmlupro'])
    gr.study.atomic_json(desk.root/SMALL/'providers-done.json', dict(datasets=[AIME], only=['x']))
    assert not sr.providers_done(desk.root/SMALL, [AIME]) and sr.providers_done(desk.root/SMALL, [AIME], ['x'])


def test_unknown_task_or_item(desk):
    with pytest.raises(RuntimeError, match='unknown task'):
        go(desk, SMALL, ('alone',))
    with pytest.raises(RuntimeError, match='unknown item'):
        go(desk, SMALL, ('provider',), only=['aime2025/test/99'])


def test_the_plan_names_the_cue_the_step_request_and_the_pinned_files(monkeypatch):
    p, fingerprint = sr.plan()
    assert p['step_request'] == boundaries.STEP_REQUEST and p['wording'] == cr.CUES['user']
    assert {'boundaries.py', 'measurement/exposure.py', 'review-1213/careful_run.py', 'study.py'} <= set(p['files'])
    monkeypatch.setattr(sr, 'VERSION', sr.VERSION + 1)
    assert sr.plan()[1] != fingerprint


def test_each_step_is_also_answered_at_once_in_a_closed_thinking(desk):
    go(desk, SMALL, ('provider',))
    done = go(desk, LARGE, ('immediate',))
    assert done['generated'] == dict(immediate=10)
    received = desk.solved[1:]
    assert all(r['model'] == LARGE and r['res']['stages'][0]['prompt'].endswith('\n</think>\n\n') for r in received)
    assert all(cr.CUES['user'][SMALL] not in r['prefix'] for r in received)
    source = desk.store[SMALL].read('provider', sr.provider_key(AIME, ITEM['id'], SMALL))
    text = desk.models[SMALL].tokenizer.decode(source['ids'][:source['steps'][0]['tokens']])
    row = desk.store[LARGE].read('immediate', sr.immediate_key(AIME, ITEM['id'], LARGE, 1, gr.rs.sha_text(text)))
    assert row['sent'] and row['budget'] == 0 and row['step'] == 1 and text in received[0]['prefix']
    both = go(desk, LARGE, ('reviewed', 'immediate'))
    assert both['generated'] == dict(reviewed=10)  # the immediate records are kept
