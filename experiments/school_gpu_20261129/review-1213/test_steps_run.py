"""CPU-only checks for steps_run.py against the pinned 8fbd2d07 library (mock models, no GPU).

    URP_FOLLOWUP_LIBRARY=<8fbd2d07 checkout>/src python -m pytest -q -p no:cacheprovider review-1213/test_steps_run.py
"""
import contextlib
import os

import numpy as np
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


def steps(answer_at=None, broken_at=None, ends=True):
    """A ten-step thinking as the provider writes it after the prompt's 'Step 1:'."""
    out = []
    for n in range(1, 11):
        body = 'so x = 81' if n == answer_at else f'work on part {chr(96 + n)}'
        opening = f'Step {n}: ' if n != broken_at else f'Step {n}: a first try\nStep {n}: '
        out.append(f'{opening}{body}\n' + (f'[END STEP {n}]\n' if ends else '\n'))
    return ''.join(out)[len(sr.START):] + 'Done.'


class Clock:
    def __init__(self):
        self.ticks_us = []


@pytest.fixture
def desk(tmp_path, models, monkeypatch):  # noqa: F811
    """Mock models whose ten-step requests write `texts[model]`; every solved request is listed."""
    monkeypatch.setattr(gr.rc, 'residency', lambda m: dict(models=sorted(m)))

    def template(self, messages, tokenize=False, add_generation_prompt=True, enable_thinking=True):
        # The mock renders only the first message; render every one the way the Qwen3 template does.
        body = ''.join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in messages)
        return body + '<|im_start|>assistant\n' + ('<think>\n' if enable_thinking else '<think>\n\n</think>\n\n')
    monkeypatch.setattr(type(models[SMALL].tokenizer), 'apply_chat_template', template)
    monkeypatch.setattr(sr, 'make_clock', lambda model: Clock())

    class Unforced:  # the mock backend has no HF generate; StepForcer is tested on its own below
        def __init__(self, tokenizer):
            self.prefix_size, self.events, self.forced_tokens, self.step = None, [], 0, 1

    @contextlib.contextmanager
    def no_forcing(model, forcer):
        forcer.prefix_size = 0
        yield
    monkeypatch.setattr(sr, 'StepForcer', Unforced)
    monkeypatch.setattr(sr, 'force_steps', no_forcing)
    texts = {SMALL: steps(), LARGE: steps()}
    real_generate, real_solve = MockBackend.generate, study.solve

    def generate(self, prompt, *args, **kwargs):
        out = real_generate(self, prompt, *args, **kwargs)
        if sr.SYSTEM not in prompt:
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


def test_a_step_ends_where_the_line_of_the_next_step_begins(models):  # noqa: F811
    tok = models[SMALL].tokenizer
    ids = tok.encode(steps())
    found, errors = sr.find_steps(ids, tok)
    assert [s for s, _ in found] == list(range(1, 11)) and errors == [] and found[-1][1] == len(ids)
    whole = sr.text_of(ids, len(ids), tok)
    for s, k in found[:-1]:
        text = sr.text_of(ids, k, tok)
        assert text.startswith('Step 1: work') and text.endswith(f'[END STEP {s}]\n')
        assert whole[len(text):].startswith(f'Step {s + 1}:')


def test_steps_are_found_without_the_end_lines(models):  # noqa: F811
    tok = models[SMALL].tokenizer
    ids = tok.encode(steps(ends=False))
    found, errors = sr.find_steps(ids, tok)
    assert [s for s, _ in found] == list(range(1, 11)) and errors == []
    assert sr.text_of(ids, found[2][1], tok).endswith('work on part c\n\n')


def test_a_repeated_step_line_is_an_error_and_the_search_goes_on(models):  # noqa: F811
    tok = models[SMALL].tokenizer
    ids = tok.encode(steps(broken_at=4))
    found, errors = sr.find_steps(ids, tok)
    assert [s for s, _ in found] == list(range(1, 11)) and [e[0] for e in errors] == [4]
    assert 'a first try\nStep 4: work on part d' in sr.text_of(ids, found[3][1], tok)


def test_a_skipped_step_ends_the_steps(models):  # noqa: F811
    tok = models[SMALL].tokenizer
    text = steps().replace('Step 5: work on part e\n[END STEP 5]\n', '')
    found, errors = sr.find_steps(tok.encode(text), tok)
    assert [s for s, _ in found] == [1, 2, 3] and [e[0] for e in errors] == [6, 7, 8, 9, 10]


def test_the_provider_finishes_its_answer_and_every_token_is_timed(desk):
    pinned = gr.ctl.think_prompt
    done = go(desk, SMALL, ('provider',))
    assert done["failures"] == [], done["failures"]
    assert done["generated"] == dict(provider=1)
    assert gr.ctl.think_prompt is pinned  # the solver's prompt is put back
    run = desk.solved[0]
    prompt = run['res']['stages'][0]['prompt']
    assert run['timed'] and run['prefix'] == '' and prompt.endswith('<|im_start|>assistant\n<think>\nStep 1:')
    assert prompt.count(sr.SYSTEM) == 1 and boundaries.STEP_REQUEST not in prompt
    assert prompt.index(sr.SYSTEM) < prompt.index(study.question_prompt(ITEM, 3))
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
        text = sr.text_of(source['ids'], source['steps'][n - 1]['tokens'], desk.models[SMALL].tokenizer)
        assert text.startswith('Step 1:') and (n == 10 or text.endswith(f'[END STEP {n}]\n'))
        assert r['prefix'] == text + cue
        prompt = r['res']['stages'][0]['prompt']
        assert sr.SYSTEM not in prompt and prompt.endswith('<think>\n' + text + cue)
    row = desk.store[LARGE].read('reviewed', sr.reviewed_key(AIME, ITEM['id'], LARGE, 3, gr.rs.sha_text(
        sr.text_of(source['ids'], source['steps'][2]['tokens'], desk.models[SMALL].tokenizer))))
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
    text = ''.join(f'Step {n}: the answer is (B)\n[END STEP {n}]\n' for n in range(1, 3))[len(sr.START):]
    ids = tok.encode(text)
    (first,), _ = sr.find_steps(ids, tok)  # step 2 is still open: no line of a step 3
    row = dict(ids=ids, steps=[dict(step=1, tokens=first[1], seconds=0.5)])
    (p,) = sr.points(row, tok, item)
    assert p['action'] == 'keep' and p['gold_selection'] and p['text'] == 'Step 1: the answer is (B)\n[END STEP 1]\n'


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
    assert p['system'] == sr.SYSTEM and p['start'] == 'Step 1:' and p['version'] == 6
    assert "think it through" in sr.SYSTEM and "you must write all ten" in sr.SYSTEM
    assert p['forcing']['cap'] == sr.STEP_CAP and p['forcing']['rules'] == sr.StepForcer.__doc__
    assert "'[END STEP N]'" in sr.SYSTEM and "'Step N:'" in sr.SYSTEM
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
    text = sr.text_of(source['ids'], source['steps'][0]['tokens'], desk.models[SMALL].tokenizer)
    row = desk.store[LARGE].read('immediate', sr.immediate_key(AIME, ITEM['id'], LARGE, 1, gr.rs.sha_text(text)))
    assert row['sent'] and row['budget'] == 0 and row['step'] == 1 and text in received[0]['prefix']
    both = go(desk, LARGE, ('reviewed', 'immediate'))
    assert both['generated'] == dict(reviewed=10)  # the immediate records are kept


class Chars:
    """One token per character; the end of thinking and the end of the message are single tokens."""
    END, EOS, SIZE = 1000, 1001, 1002
    eos_token_id = 1001
    all_special_ids = (1001,)

    def encode(self, text, add_special_tokens=False):
        return [self.END] if text == sr.THINK_END else [ord(c) for c in text]

    def decode(self, ids, skip_special_tokens=False):
        return ''.join({self.END: sr.THINK_END, self.EOS: '<|im_end|>'}.get(i, chr(i)) for i in ids)


def write(script, cap=10_000, grace=10, wants=Chars.END, forced_at=None, limit=5000):
    """Greedy generation of a model that writes `script` and then wants to stop (`wants`), else writes 'x'.
    A forced token moves the model on in its script only if it is the token the model wanted.
    Returns the thinking (ids before the end of thinking), the forcer, and the positions of forced tokens."""
    tok, prompt = Chars(), 5
    f = sr.StepForcer(tok, cap=cap, grace=grace)
    f.prefix_size = prompt
    ids, pos = [0] * prompt, 0
    while len(ids) - prompt < limit:
        scores = np.full((1, Chars.SIZE), -1.0)
        if pos < len(script):
            scores[0, ord(script[pos])] = 5.0
        else:
            scores[0, wants], scores[0, ord('x')] = 5.0, 4.0
        if forced_at is not None and len(ids) - prompt >= forced_at:  # BoundedThought closes the thinking
            scores[:] = -np.inf
            scores[0, Chars.END] = 0.0
        token = int(f(np.array([ids]), scores)[0].argmax())
        pos += pos < len(script) and token == ord(script[pos])
        ids.append(token)
        if token in (Chars.END, Chars.EOS):
            break
    out = ids[prompt:]
    forced = {e['at'] + i for e in f.events for i in range(e['tokens'])}
    return out[:-1] if out[-1] in (Chars.END, Chars.EOS) else out, f, forced


def test_a_model_that_writes_its_ten_steps_is_left_as_it_wrote_them():
    script = steps()
    trace, f, _ = write(script)
    assert Chars().decode(trace) == script
    assert write(script, wants=Chars.EOS)[1].events[-1] == dict(kind='close', step=10, at=len(trace), tokens=1,
                                                                model_agreed=False)
    found, errors = sr.find_steps(trace, Chars())
    assert [s for s, _ in found] == list(range(1, 11)) and errors == []
    assert [e['kind'] for e in f.events] == ['number'] * 9 and all(e['model_agreed'] for e in f.events)


def test_a_whole_solution_inside_step_1_is_closed_at_line_breaks_into_ten_steps():
    script = ' ' + ''.join(f'line {i} of the work.\n' for i in range(40))
    trace, f, forced = write(script, cap=40)
    found, errors = sr.find_steps(trace, Chars())
    assert [s for s, _ in found] == list(range(1, 11)) and errors == []
    assert [e['kind'] for e in f.events] == ['cap'] * 9 and [e['step'] for e in f.events] == list(range(2, 11))
    own = [t for i, t in enumerate(trace) if i not in forced]
    assert Chars().decode(own) == script  # every token the model wrote is kept, in order
    text = sr.text_of(trace, len(trace), Chars())
    assert all(f'[END STEP {n}]\n\nStep {n + 1}:' in text for n in range(1, 10))
    for s, k in found[:-1]:  # each closed step ends at a line break, after at least `cap` tokens of the step
        assert sr.text_of(trace, k, Chars()).endswith(f'[END STEP {s}]\n\n')


def test_a_step_without_a_line_break_is_closed_where_it_stands_after_the_grace():
    trace, f, _ = write(' ' + 'word ' * 200, cap=40, grace=10)
    found, errors = sr.find_steps(trace, Chars())
    assert len(found) == 10 and errors == [] and f.events[0]['at'] == 50
    assert sr.text_of(trace, found[0][1], Chars()).endswith('word\n[END STEP 1]\n\n')


@pytest.mark.parametrize('wants', [Chars.END, Chars.EOS])
def test_the_thinking_cannot_end_before_step_10_holds_work(wants):
    trace, f, _ = write(' solve it.\n', wants=wants)
    found, errors = sr.find_steps(trace, Chars())
    assert [s for s, _ in found] == list(range(1, 11)) and errors == []
    closed = ['close'] if wants == Chars.EOS else []  # the end of the message becomes the end of thinking
    assert [e['kind'] for e in f.events] == ['end'] * 9 + closed
    assert all(e['model_agreed'] is False for e in f.events)
    assert sr.text_of(trace, len(trace), Chars()).endswith('Step 10:x')  # step 10 got work, then it ended


def test_a_wrong_step_number_is_replaced_by_the_next_one():
    script = ' a\n[END STEP 1]\nStep 3: b\n'
    trace, f, _ = write(script)
    assert f.events[0] == dict(kind='number', step=2, at=len(' a\n[END STEP 1]\nStep '), tokens=2,
                               model_agreed=False)
    assert sr.text_of(trace, len(trace), Chars()).startswith('Step 1: a\n[END STEP 1]\nStep 2:')


def test_a_token_forced_by_another_processor_is_left_alone():
    trace, f, _ = write(' ' + 'word ' * 200, forced_at=30)
    assert len(trace) == 30 and f.events == [] and f.step == 1


def test_the_forcer_joins_the_logits_processors_of_one_generation_and_is_taken_away_after():
    class Inner:
        def generate(self, **kwargs):
            return kwargs['logits_processor']

    class Model:
        model = Inner()
    forcer = sr.StepForcer(Chars())
    with sr.force_steps(Model, forcer):
        assert Model.model.generate(input_ids=np.zeros((1, 7)), logits_processor=['pinned']) == ['pinned', forcer]
        with pytest.raises(RuntimeError, match='one generation per step forcer'):
            Model.model.generate(input_ids=np.zeros((1, 7)), logits_processor=[])
    assert forcer.prefix_size == 7 and 'generate' not in vars(Model.model)
