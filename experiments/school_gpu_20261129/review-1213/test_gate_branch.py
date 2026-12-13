"""CPU-only checks for gate_branch.py against the pinned 8fbd2d07 library (mock models, no GPU).

    URP_FOLLOWUP_LIBRARY=<8fbd2d07 checkout>/src python -m pytest -q -p no:cacheprovider review-1213/test_gate_branch.py
"""
import os
import sys
from pathlib import Path

import pytest

LIB = os.environ.get('URP_FOLLOWUP_LIBRARY')
if not LIB:
    pytest.skip('needs the pinned 8fbd2d07 library in URP_FOLLOWUP_LIBRARY', allow_module_level=True)
HERE = Path(__file__).resolve().parent
sys.path[:0] = [LIB, str(HERE), str(HERE.parent/'review-1209')]

import calibrate_review as cal
import gate_branch as gb
import review_continue as rc
import review_screened as rs
import study
import test_review_screened as t

from handoff.backend import MockBackend

SMALL, LARGE = study.MODEL_KEYS
CFG = {'aime2025': t.CFG}


@pytest.fixture
def models():
    return {k: MockBackend(study.MODELS[k]) for k in study.MODEL_KEYS}


def keep(provider, method, level, text, item=t.ITEM, old=False):
    return dict(t.plain_cell('keep', provider, method, level, text=text), item=item, previous_screened_correct=old)


def cells(tmp_path, models):
    return [
        t.screened_cell(tmp_path, models, SMALL, 'online', 16384, name='a'),
        t.screened_cell(tmp_path, models, SMALL, 'offline', 100, name='b'),  # same screened prefix as 'a'
        keep(SMALL, 'online', 8192, 'An early online prefix'),               # no calibration group uses this one
        keep(SMALL, 'offline', 50, 'Half of a line of'),
        t.plain_cell('no_delivery', LARGE, 'offline', 50),
        keep(LARGE, 'offline', 25, 'The larger model began with', old=True),
    ]


def test_requests_are_every_delivered_prefix_once(tmp_path, models):
    reqs = gb.requests(cells(tmp_path, models))
    assert [(r['key'][0], r['cells'], r['prefix_tokens']) for r in reqs] == [
        (LARGE, ['online:16384', 'offline:100'], 7), (LARGE, ['online:8192'], 20), (LARGE, ['offline:50'], 20),
        (SMALL, ['offline:25'], 20)]
    assert reqs[0]['text'] == t.SCREENED and reqs[0]['key'] == (LARGE, rs.sha_text(t.SCREENED))
    with pytest.raises(RuntimeError, match='two items'):
        gb.requests([keep(SMALL, 'offline', 50, 'Same text'),
                     keep(SMALL, 'offline', 50, 'Same text', item=dict(t.ITEM, id='aime2025/test/3'))])


def test_gates_ask_for_one_decision_and_differ_by_provider():
    for name, spec in gb.GATES.items():
        small, large = spec['cue'][SMALL], spec['cue'][LARGE]
        for cue in (small, large):
            assert 'I will decide one thing only' in cue and 'KEEP' in cue and 'DISCARD' in cue
            assert 'I will not go on solving the problem in this step.' in cue
            assert 'A thought that is unfinished, or a doubt that the reasoning raises itself, is not a reason' in cue
            assert 'smaller model' not in cue and 'larger model' not in cue  # who wrote it is not said in the thought
            assert cue.endswith('Decision:') == (name != 'check')
            assert cue.startswith('\n\nBefore continuing,') == (name != 'word_external')
        assert 'it may contain a mistake' in small and 'most likely right' not in small
        assert 'most likely right' in large and 'it may contain a mistake' not in large
        assert 0 < spec['budget'] <= 800
    shown = gb.GATES['word_external']['external']
    assert 'smaller model (Qwen3-4B)' in shown[SMALL] and 'it may contain a mistake' in shown[SMALL]
    assert 'larger model (Qwen3-8B)' in shown[LARGE] and 'most likely right' in shown[LARGE]
    assert all('{attempt}' in v and 'it may stop partway' in v for v in shown.values())
    assert 'external' not in gb.GATES['word'] and 'external' not in gb.GATES['check']


def test_decision_is_read_from_the_added_text():
    assert gb.decision('word', ' KEEP. The setup matches the problem.') == 'KEEP'
    assert gb.decision('word', '\nDISCARD\nThe grid has 12 sides, not 16.') == 'DISCARD'
    assert gb.decision('word_external', ' **DISCARD** because the case split is wrong; I would not KEEP it.') == 'DISCARD'
    assert gb.decision('word', ' I would keep going.') is None      # the word itself has to be written
    assert gb.decision('word', '') is None and gb.decision('word', None) is None
    assert gb.decision('check', ' the reasoning reads the problem as asked. Decision: KEEP') == 'KEEP'
    assert gb.decision('check', ' KEEP or DISCARD? The setup counts 5 inner sides.\nDecision: **DISCARD**') == 'DISCARD'
    assert gb.decision('check', ' it seems fine, I would KEEP it') is None  # no decision line yet


@pytest.mark.parametrize('gate', ['word', 'check'])
def test_ask_puts_the_question_after_the_received_reasoning(tmp_path, models, gate):
    req = gb.requests(cells(tmp_path, models))[0]
    seen = []
    real = study.solve
    study.solve = lambda *a, **k: seen.append((a, real(*a, **k))) or seen[-1][1]
    try:
        row = gb.ask(models, CFG, req, gate)
    finally:
        study.solve = real
    args, res = seen[0]
    cue = gb.GATES[gate]['cue'][SMALL]
    sent = res['stages'][0]['prompt']
    assert args[3] == gb.GATES[gate]['budget'] and args[4] == t.SCREENED + cue
    assert sent.endswith('<think>\n' + t.SCREENED + cue + '\n') and sent.count('<think>\n') == 1
    assert sent == req['cell']['screened_ref']['prompt'][:-1] + cue + '\n'  # the plain request plus the cue
    assert res['stages'][0]['seed'] == req['cell']['screened_ref']['seed']
    assert row['gate'] == gate and row['receiver'] == LARGE and row['provider'] == SMALL and row['seed'] == 17
    assert row['cells'] == ['online:16384', 'offline:100'] and row['prefix_sha'] == rs.sha_text(t.SCREENED)
    assert row['prompt_sha'] == rs.sha_text(sent) and row['trace_tokens'] <= row['budget'] == row['room']
    assert row['decision'] == gb.decision(gate, row['text']) and row['seconds'] == res['seconds']


def test_external_gate_shows_the_reasoning_as_another_models_attempt(tmp_path, models):
    for req in (gb.requests(cells(tmp_path, models))[0], gb.requests(cells(tmp_path, models))[3]):
        provider = req['cell']['provider']
        seen = []
        real = study.solve
        study.solve = lambda *a, **k: seen.append(real(*a, **k)) or seen[-1]
        try:
            row = gb.ask(models, CFG, req, 'word_external')
        finally:
            study.solve = real
        prompt = seen[0]['stages'][0]['prompt']
        head, thought = prompt.split('<think>\n')
        assert thought == gb.GATES['word_external']['cue'][provider] + '\n' and req['text'] not in thought
        assert '--- reasoning so far ---\n' + req['text'] + '\n--- end of the reasoning so far ---' in head
        assert ('smaller model (Qwen3-4B)' in head) == (provider == SMALL)
        assert ('larger model (Qwen3-8B)' in head) == (provider == LARGE)
        assert head.index(t.ITEM['question']) < head.index('--- reasoning so far') < head.index('Return a single integer')
        assert row['prompt_sha'] == rs.sha_text(prompt) and row['receiver'] == study.other(provider)


def test_ask_records_a_request_that_does_not_fit(tmp_path, models, monkeypatch):
    req = gb.requests(cells(tmp_path, models))[0]
    monkeypatch.setattr(study, 'solve', lambda *a, **k: dict(status='unavailable', cause='too long', stages=[],
                                                              evaluation={}, flags=[], seconds=0.1,
                                                              additional_trace=None, observations=[]))
    row = gb.ask(models, CFG, req, 'word')
    assert row['termination'] == 'not_sent' and row['decision'] is None and row['cause'] == 'too long'


def solo(seconds, output, alone, alone_seconds=300.0, alone_tokens=9000):
    return dict(seconds=str(seconds), output=str(output), solo_full_correct=str(alone),
                solo_full_seconds=str(alone_seconds), solo_full_tokens=str(alone_tokens))


def test_branches_read_the_saved_cost_of_each_branch(tmp_path, models):
    cut = t.screened_cell(tmp_path, models, SMALL, 'online', 16384, name='a')
    b = gb.branches(cut, solo(999.0, 99999, False))
    donor = cut['screened_point']['cost']['seconds']
    assert donor == 6.0 and b['donor_seconds'] == donor  # 10.0 for the pair minus 4.0 for its receiver
    assert b['keep'] == dict(correct=True, seconds=4.0, tokens=cut['screened_ref']['previous_receiver_output'])
    assert b['discard'] == dict(correct=False, seconds=300.0, tokens=9000)
    plain = keep(SMALL, 'offline', 50, 'Half of a line of', old=True)
    b = gb.branches(plain, solo(130.0, 520, True))
    assert b['donor_seconds'] == 30.0 and b['keep'] == dict(correct=True, seconds=100.0, tokens=500)
    assert b['discard']['correct'] is True
    with pytest.raises(RuntimeError, match='not usable'):
        gb.branches(plain, solo(20.0, 520, True))  # less than the provider's own time up to the cut


def test_score_follows_the_decision_of_each_prefix():
    item = lambda n: dict(t.ITEM, id='aime2025/test/%d' % n)
    made = [keep(SMALL, 'offline', 50, 'wrong setup', item=item(17)),             # only the receiver alone is right
            keep(SMALL, 'offline', 25, 'right start', item=item(9), old=True),    # only the continuation is right
            keep(SMALL, 'online', 8192, 'easy item', item=item(2), old=True),     # both right
            keep(SMALL, 'online', 16384, 'not judged', item=item(3), old=True),
            t.plain_cell('no_delivery', SMALL, 'offline', 75),
            keep(LARGE, 'offline', 50, 'larger one', item=item(2), old=True)]
    baseline = {('aime2025/test/17', SMALL, 'offline', 50): solo(130.0, 520, True),
                ('aime2025/test/9', SMALL, 'offline', 25): solo(130.0, 520, False),
                ('aime2025/test/2', SMALL, 'online', 8192): solo(130.0, 520, True),
                ('aime2025/test/3', SMALL, 'online', 16384): solo(130.0, 520, True),
                ('aime2025/test/2', LARGE, 'offline', 50): solo(80.0, 120, False, 50.0, 700)}

    def row(receiver, text, said, seconds=10.0, tokens=40):
        return dict(receiver=receiver, prefix_sha=rs.sha_text(text), decision=said, seconds=seconds, trace_tokens=tokens)
    rows = [row(LARGE, 'wrong setup', 'DISCARD'), row(LARGE, 'right start', 'KEEP'), row(LARGE, 'easy item', 'DISCARD'),
            row(SMALL, 'larger one', None)]
    out = gb.score(made, baseline, rows, 'word')
    a = out[SMALL+'->'+LARGE]
    assert (a['cells'], a['judged'], a['not_judged_yet']) == (5, 3, 1)
    assert (a['decided_DISCARD'], a['decided_KEEP']) == (2, 1)
    assert (a['gate'], a['plain_continuation'], a['receiver_alone'], a['better_branch']) == (3, 2, 2, 3)
    assert (a['only_discard_is_right'], a['only_discard_is_right_and_taken']) == (1, 1)
    assert (a['only_keep_is_right'], a['only_keep_is_right_and_taken']) == (1, 1)
    # provider 30 s to the cut + 10 s decision + the branch: 300 s alone twice, 100 s continuation once
    assert a['mean_seconds_to_answer'] == dict(gate=(340.0 + 140.0 + 340.0)/3, plain_continuation=130.0,
                                               receiver_alone=300.0)
    assert a['mean_receiver_tokens'] == dict(gate=(9040 + 540 + 9040)/3, plain_continuation=500.0, receiver_alone=9000.0)
    b = out[LARGE+'->'+SMALL]
    assert (b['cells'], b['judged'], b['decided_None'], b['gate'], b['plain_continuation']) == (1, 1, 1, 1, 1)  # unread: KEEP
    assert b['mean_seconds_to_answer']['gate'] == 30.0 + 10.0 + 50.0 and b['mean_receiver_tokens']['gate'] == 40 + 100
    empty = gb.score(made, baseline, [], 'word')[SMALL+'->'+LARGE]
    assert empty['judged'] == 0 and empty['not_judged_yet'] == 4 and empty['mean_seconds_to_answer'] == {}


def test_run_saves_each_row_and_resumes(tmp_path, models, monkeypatch):
    made = cells(tmp_path, models)
    monkeypatch.setattr(gb, 'STORE', tmp_path/'gate')
    monkeypatch.setattr(rs, 'prepare', lambda: (None, CFG, None, None, None, made))
    monkeypatch.setattr(rc, 'load_models', lambda cfg: (models, {SMALL: 1.0, LARGE: 1.0}))
    monkeypatch.setattr(gb.base, 'BASE', tmp_path)
    monkeypatch.setattr(MockBackend, 'close', lambda self: None, raising=False)
    calls = []
    real = study.solve
    monkeypatch.setattr(study, 'solve', lambda *a, **k: calls.append(a[3]) or real(*a, **k))
    gb.run(['word', 'check'])
    assert calls == [150] * 4 + [800] * 4  # four unique prefixes for each gate, with the gate's own cap
    saved = study.read_json(gb.result_file('check'))
    assert len(saved['rows']) == 4 and saved['cue'] == gb.GATES['check']['cue'] and saved['budget'] == 800
    assert sum(saved['decisions'].values()) == 4
    assert study.read_json(tmp_path/'gate'/'status.json')['state'] == 'completed'
    gb.run(['word', 'check'])
    assert len(calls) == 8  # saved rows are not asked again
    gb.run(['word_external'], [t.ITEM['id']])
    assert calls[8:] == [150] * 4 and len(gb.read_rows('word_external')) == 4
    with pytest.raises(RuntimeError, match='no request is left'):
        gb.run(['word'], ['aime2025/test/99'])
    with pytest.raises(RuntimeError, match='unknown gate'):
        gb.run(['nope'])
