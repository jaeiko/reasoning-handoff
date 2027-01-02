"""CPU-only checks for close_replay.py against the pinned 8fbd2d07 library (mock models, no GPU).

    URP_FOLLOWUP_LIBRARY=<8fbd2d07 checkout>/src python -m pytest -q -p no:cacheprovider review-1213/test_close_replay.py
"""
import contextlib
import os

import numpy as np
import pytest

if not os.environ.get('URP_FOLLOWUP_LIBRARY'):
    pytest.skip('needs the pinned 8fbd2d07 library in URP_FOLLOWUP_LIBRARY', allow_module_level=True)

import close_replay as cl
import test_steps_run as ts
from test_gate_run import models  # noqa: F401  (fixture)
from test_steps_run import desk  # noqa: F401  (fixture)

from handoff.backend import MockBackend

sr, gr, study, cr = cl.sr, cl.gr, cl.study, cl.cr
SMALL, LARGE, AIME, ITEM, CFG = ts.SMALL, ts.LARGE, ts.AIME, ts.ITEM, ts.CFG
Chars = ts.Chars
STOP = '<|im_end|>'


def test_the_closer_forces_the_end_of_thinking_once_and_leaves_the_rest():
    c = cl.ThinkCloser(Chars())
    c.prefix_size = 5
    first = np.full((1, Chars.SIZE), -1.0)
    first[0, Chars.EOS] = 9.0  # the model wanted to end the message here
    out = c(np.zeros((1, 5), dtype=int), first)
    assert int(out[0].argmax()) == Chars.END and np.isinf(out[0, Chars.EOS]) and c.forced == 1
    later = np.arange(Chars.SIZE, dtype=float)[None, :]
    assert (c(np.zeros((1, 6), dtype=int), later.copy()) == later).all() and c.forced == 1


def test_the_closer_does_nothing_before_it_sees_its_generation():
    c = cl.ThinkCloser(Chars())
    s = np.arange(Chars.SIZE, dtype=float)[None, :]
    assert (c(np.zeros((1, 5), dtype=int), s.copy()) == s).all() and c.forced == 0


def test_the_ends_of_a_message_are_every_special_token_but_the_end_of_thinking():
    assert cl.stops_of(Chars()) == {STOP}


def record(own, stop=STOP, tokens=None, **kw):
    text = own + stop
    rec = dict(sent=True, status='quality_failure', termination='incomplete', text=text, predicted=None,
               correct=False, output_tokens=len(own) + 1 if tokens is None else tokens, dataset='mmlupro', gold='B')
    return dict(rec, **kw)


def test_the_own_thinking_is_the_text_before_the_end_of_the_message():
    own, n = cl.own_text(record(' It holds.\n\n<answer>B</answer>'), Chars(), {STOP})
    assert own == ' It holds.\n\n<answer>B</answer>' and n == len(own)


@pytest.mark.parametrize('rec', [
    record(' It holds.', stop=''),  # no end of the message
    record(' It holds.', tokens=3),  # the text does not give back the counted tokens
    record(' It holds.' + sr.THINK_END),  # a closed thinking is not this case
])
def test_a_text_that_is_not_an_end_inside_the_thinking_is_refused(rec):
    with pytest.raises(RuntimeError):
        cl.own_text(rec, Chars(), {STOP})


def test_only_requests_that_never_closed_the_thinking_meet_the_rule():
    assert cl.ended_in_thinking(record('x'))
    assert not cl.ended_in_thinking(record('x', termination='budget'))
    assert not cl.ended_in_thinking(record('x', status='completed', termination='natural'))
    assert not cl.ended_in_thinking(record('x', sent=False))


def test_the_plain_count_reads_the_last_answer_written_inside_the_thinking():
    assert cl.lenient(record('<answer>A</answer> no, <answer>B</answer>'))
    assert not cl.lenient(record('<answer>A</answer>'))
    assert not cl.lenient(record('no answer at all'))
    assert cl.lenient(record('<answer> 081 </answer>', dataset=AIME, gold='81'))
    assert cl.lenient(dict(record('x'), status='completed', termination='natural', predicted='B', correct=True))


def test_the_three_scores_of_a_record():
    done = dict(record('<answer>B</answer>'), provider=LARGE, receiver=SMALL, step=3, record_digest='d1')
    kept = dict(done, status='completed', termination='natural', predicted='B', correct=True, record_digest='d2')
    assert cl.outcomes(kept, {}) == (True, True, True)
    assert cl.outcomes(done, {}) == (False, None, True)  # its closed request is not there yet
    assert cl.outcomes(done, {'d1': dict(correct=False)}) == (False, False, True)
    s = cl.summary([done, kept], {'d1': dict(correct=True)})
    assert s[f'{LARGE}>{SMALL}|mmlupro|all'] == dict(n=2, rule=1, closed=2, plain=2, ended=1, missing=0)
    assert s[f'{LARGE}>{SMALL}|mmlupro|3']['n'] == 2


@pytest.fixture
def ended(desk, monkeypatch):  # noqa: F811
    """A reviewed record of the 8B, made by the mock run, as if the 8B had ended the message in its thinking."""
    ts.go(desk, SMALL, ('provider',))
    ts.go(desk, LARGE, ('reviewed',))
    source = desk.store[SMALL].read('provider', sr.provider_key(AIME, ITEM['id'], SMALL))
    tok = desk.models[LARGE].tokenizer
    point = sr.points(source, desk.models[SMALL].tokenizer, ITEM)[2]
    rec = desk.store[LARGE].read('reviewed', sr.reviewed_key(AIME, ITEM['id'], LARGE, 3, point['prefix_sha']))
    own = ' It holds, so <answer>81</answer>'
    rec = dict(rec, status='quality_failure', termination='incomplete', predicted=None, correct=False,
               text=own + STOP, output_tokens=len(tok.encode(own, add_special_tokens=False)) + 1)
    monkeypatch.setattr(cl, 'stops_of', lambda tokenizer: {STOP})

    class Closer(cl.ThinkCloser):  # the mock tokenizer has no single '</think>' token; the rule is tested above
        def __init__(self, tokenizer):
            self.end_id, self.prefix_size, self.forced = 0, None, 0
    monkeypatch.setattr(cl, 'ThinkCloser', Closer)
    return rec, source, point, own


def test_the_request_is_rebuilt_as_it_stood_when_the_message_ended(desk, ended):  # noqa: F811
    rec, source, point, own = ended
    m = desk.models[LARGE]
    r = cl.rebuild(rec, source, ITEM, m.tokenizer, m.spec, {STOP})
    assert r['prefix'] == point['text'] + cr.CUES['user'][SMALL] + own and r['own'] == own
    assert gr.rs.sha_text(r['planned'][:-len(own)]) == rec['prompt_sha']
    for broken in (dict(rec, prefix_sha='0' * 64), dict(rec, prompt_sha='0' * 64), dict(rec, provider_record='x'),
                   dict(rec, cue_text='Before continuing.')):
        with pytest.raises(RuntimeError):
            cl.rebuild(broken, source, ITEM, m.tokenizer, m.spec, {STOP})


def test_the_closed_request_asks_only_for_the_answer(desk, ended, monkeypatch):  # noqa: F811
    rec, source, point, own = ended
    real = MockBackend.generate
    seen = []

    @contextlib.contextmanager
    def closing(model, closer):  # the mock has no HF generate: do what the forced first '</think>' does
        closer.prefix_size = 0
        closer(np.zeros((1, 0), dtype=int), np.zeros((1, 2000)))

        def generate(self, prompt, *args, **kwargs):
            seen.append(prompt)
            out = real(self, prompt, *args, **kwargs)
            raw = out['raw_text'].replace(ts.MOCK_TRACE, '')
            ids = self.tokenizer.encode(raw)
            return dict(out, ids=ids, raw_text=raw, text=raw, output_tokens=len(ids),
                        bounded_thinking=dict(out['bounded_thinking'], trace_tokens=0, termination='natural'))
        monkeypatch.setattr(MockBackend, 'generate', generate)
        try:
            yield
        finally:
            monkeypatch.setattr(MockBackend, 'generate', real)
    monkeypatch.setattr(sr, 'force_steps', closing)
    row = cl.close(desk.models, CFG, ITEM, LARGE, rec, source)
    assert seen and seen[-1].endswith('<think>\n' + point['text'] + cr.CUES['user'][SMALL] + own)
    assert row['completes'] == rec['record_digest'] and row['forced_close'] == 1 and row['trace_tokens'] == 0
    assert row['original_prompt_sha'] == rec['prompt_sha'] and row['own_tokens'] == rec['output_tokens'] - 1
    assert row['step'] == 3 and row['provider'] == SMALL and row['predicted'] is not None


def test_a_generation_the_closer_did_not_see_is_refused(desk, ended, monkeypatch):  # noqa: F811
    rec, source, _, _ = ended
    # the desk's forcing stand-in sets the input size but never calls the closer
    with pytest.raises(RuntimeError, match='the closer did not see the generation once'):
        cl.close(desk.models, CFG, ITEM, LARGE, rec, source)
