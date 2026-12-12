"""CPU-only checks for calibrate_review.py against the pinned 8fbd2d07 library (mock models, no GPU).

    URP_FOLLOWUP_LIBRARY=<8fbd2d07 checkout>/src python -m pytest -q -p no:cacheprovider review-1209/test_calibrate_review.py
"""
import os
import sys
from pathlib import Path

import pytest

LIB = os.environ.get('URP_FOLLOWUP_LIBRARY')
if not LIB:
    pytest.skip('needs the pinned 8fbd2d07 library in URP_FOLLOWUP_LIBRARY', allow_module_level=True)
sys.path[:0] = [LIB, str(Path(__file__).resolve().parent)]

import calibrate_review as cal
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
    other_item = dict(t.ITEM, id='aime2025/test/3')
    return [
        t.screened_cell(tmp_path, models, SMALL, 'online', 16384, name='a'),
        t.screened_cell(tmp_path, models, SMALL, 'offline', 100, name='b'),          # same screened prefix as 'a'
        keep(SMALL, 'offline', 100, 'A finished line that ends on 57.', item=other_item),
        keep(SMALL, 'offline', 50, 'Half of a line of'),
        keep(SMALL, 'online', 8192, 'An online prefix that no group uses'),
        t.plain_cell('no_delivery', LARGE, 'offline', 50),
        keep(LARGE, 'offline', 100, 'The larger model finished on 12.', old=True),
    ]


def test_requests_group_the_unique_screened_prefixes(tmp_path, models):
    reqs = cal.requests(cells(tmp_path, models))
    assert [(r['group'], r['cell']['provider'], r['cells']) for r in reqs] == [
        ('right_track', SMALL, ['online:16384', 'offline:100']),
        ('finished_wrong', SMALL, ['offline:100']),
        ('midway', SMALL, ['offline:50']),
        ('finished_wrong', LARGE, ['offline:100']),
    ]
    first = reqs[0]
    assert first['text'] == t.SCREENED and first['prefix_tokens'] == 7 and first['old_correct'] is True
    assert first['key'] == (LARGE, rs.sha_text(t.SCREENED)) and reqs[3]['old_correct'] is True


def test_one_prefix_cannot_sit_in_two_groups(tmp_path, models):
    twice = [keep(SMALL, 'offline', 100, 'Same text'), keep(SMALL, 'offline', 50, 'Same text')]
    with pytest.raises(RuntimeError, match='two calibration groups'):
        cal.requests(twice)
    with pytest.raises(RuntimeError, match='two items'):
        cal.requests([keep(SMALL, 'offline', 50, 'Same text'),
                      keep(SMALL, 'offline', 50, 'Same text', item=dict(t.ITEM, id='aime2025/test/3'))])


def solo(provider_right, receiver_right):
    return dict(provider_solo_full_correct=str(provider_right), solo_full_correct=str(receiver_right))


def test_repairable_is_a_wrong_provider_handed_to_a_receiver_that_is_right_alone():
    made = [keep(SMALL, 'online', 8192, 'Early part'), keep(SMALL, 'offline', 50, 'Half way'),
            keep(SMALL, 'online', 36864, 'The whole wrong solution'), keep(SMALL, 'offline', 100, 'The whole wrong solution'),
            keep(LARGE, 'online', 8192, 'Early part of the larger one'), keep(LARGE, 'offline', 50, 'Half of the larger one')]
    baseline = {(t.ITEM['id'], SMALL, m, lv): solo(False, True)
                for m, lv in (('online', 8192), ('offline', 50), ('online', 36864), ('offline', 100))}
    baseline.update({(t.ITEM['id'], LARGE, 'online', 8192): solo(True, False),
                     (t.ITEM['id'], LARGE, 'offline', 50): solo(False, False)})
    reqs = cal.requests(made, baseline)
    assert [(r['group'], r['cell']['provider'], r['cells']) for r in reqs] == [
        ('repairable', SMALL, ['online:8192']),
        ('repairable', SMALL, ['offline:50']),                       # repairable wins over midway
        ('finished_wrong', SMALL, ['online:36864', 'offline:100']),  # the complete reasoning stays finished_wrong
        ('midway', LARGE, ['offline:50']),                           # the receiver is wrong alone: not repairable
    ]
    assert [(r['receiver_alone'], r['provider_alone']) for r in reqs] == [(True, False)] * 3 + [(False, False)]
    assert all('labels' not in r and 'repairable' not in r for r in reqs)
    assert [r['group'] for r in cal.requests(made)] == ['midway', 'finished_wrong', 'midway']  # no solo results known
    assert [r['group'] for r in cal.sample(reqs, 1)] == ['repairable', 'finished_wrong', 'midway']


def test_sample_takes_the_hand_read_cases_first(tmp_path, models):
    items = [dict(t.ITEM, id='aime2025/test/%d' % i) for i in (0, 9, 4, 20)]
    reqs = cal.requests([keep(SMALL, 'offline', 100, 'Finished %d.' % n, item=i) for n, i in enumerate(items)]
                        + [keep(LARGE, 'offline', 100, 'Large %d.' % n, item=i) for n, i in enumerate(items)])
    picked = cal.sample(reqs, 2)
    assert [(r['cell']['provider'], r['cell']['item']['id']) for r in picked] == [
        (SMALL, 'aime2025/test/9'), (SMALL, 'aime2025/test/20'), (LARGE, 'aime2025/test/0'), (LARGE, 'aime2025/test/9')]
    assert len(cal.sample(reqs, None)) == 8
    assert {(SMALL, 'aime2025/test/10'), (SMALL, 'aime2025/test/17')} <= cal.PINNED  # the two the 8B solves alone


def test_note_goes_between_the_task_and_the_answer_format():
    asked = cal.with_note(t.ITEM, cal.NOTE[SMALL])
    prompt = study.question_prompt(asked, 3)
    assert prompt.index(t.ITEM['question']) < prompt.index('Note: the reasoning already') < prompt.index('Return a single integer')
    assert cal.with_note(t.ITEM, '') is t.ITEM


def test_candidates_keep_the_users_wording_and_differ_by_provider():
    tails = dict(user='give the answer.', sofar=' So far, the reasoning', sofar_strict=' So far, the reasoning',
                 first=' Checking the reasoning so far, first,', first_strict=' Checking the reasoning so far, first,',
                 first_recompute=' Checking the reasoning so far, first,', colon='\n\nCheck of the reasoning so far:',
                 first_restart=' Checking the reasoning so far, first,')
    for name in tails:
        small, large = cal.CANDIDATES[name]['cue'][SMALL], cal.CANDIDATES[name]['cue'][LARGE]
        for cue in (small, large):
            assert 'heading in the right direction for this problem' in cue
            assert 'take it over as it is and continue from where it stopped' in cue
            assert 'work out where it went wrong, redo the reasoning from there' in cue
            assert 'each step carefully' not in cue and 'against the problem, first' not in cue
            assert 'smaller model' not in cue and 'larger model' not in cue  # who wrote it is not said in the thought
            assert cue.endswith(tails[name])
            assert cue.endswith('give the answer.') == (name == 'user')      # `user` is the wording and nothing else
            assert ('I will not keep the earlier result just because it is already written' in cue) == name.endswith('strict')
            assert ('recompute the key intermediate results myself' in cue) == (name == 'first_recompute')
            assert ('go back to the problem statement and solve the problem again in my own way' in cue) == (
                name == 'first_restart')
        assert 'most likely right' in large and 'most likely right' not in small
        assert 'it may contain a mistake' in small and 'it may contain a mistake' not in large
    assert cal.CANDIDATES['plain'] == dict(cue=cal.NONE, note=cal.NONE)
    assert cal.CANDIDATES['plain_s18'] == dict(cue=cal.NONE, note=cal.NONE, seed=18)
    assert cal.CANDIDATES['v3']['cue'] == rc.CUES


def test_question_turn_notes_name_the_provider_and_keep_the_triage():
    for name in ('note', 'note_sofar', 'note_sofar_strict', 'note_first'):
        small, large = cal.CANDIDATES[name]['note'][SMALL], cal.CANDIDATES[name]['note'][LARGE]
        for note in (small, large):
            assert note.startswith('Note: the reasoning already in your thinking was written by a ')
            assert 'it may stop partway' in note and 'stops partway' not in note  # true for finished reasoning too
            assert 'If it is right, take it over as it is and continue from exactly where it stops.' in note
            assert 'work out where it went wrong, redo the reasoning from there, and then give the answer.' in note
            assert ('do not keep the earlier result just because it is already written' in note) == (name.endswith('strict'))
        assert 'smaller model (Qwen3-4B), so it may contain a mistake' in small
        assert 'larger model (Qwen3-8B), so it is most likely right' in large and 'only briefly' in large
        cue = cal.CANDIDATES[name]['cue']
        start = '\n\nBefore continuing, let me check the reasoning so far.'
        assert cue == (cal.NONE if name == 'note' else
                       {k: start + (' Checking it, first,' if name == 'note_first' else ' So far, the reasoning')
                        for k in (SMALL, LARGE)})


@pytest.mark.parametrize('name', sorted(n for n in cal.CANDIDATES if 'external' not in cal.CANDIDATES[n]))
def test_ask_sends_the_prefix_the_cue_and_the_note(tmp_path, models, name):
    req = cal.requests(cells(tmp_path, models))[0]
    row = cal.ask(models, CFG, req, name, 300)
    cue, note = cal.CANDIDATES[name]['cue'][SMALL], cal.CANDIDATES[name]['note'][SMALL]
    sent = study.solve(models[LARGE], cal.with_note(t.ITEM, note), t.CFG, 300, t.SCREENED + cue)['stages'][0]['prompt']
    assert row['prompt_sha'] == rs.sha_text(sent) and sent.endswith('<think>\n' + t.SCREENED + cue + '\n')
    assert ('Note: the reasoning already' in sent) == bool(note) and (not note or note in sent)
    assert row['group'] == 'right_track' and row['receiver'] == LARGE and row['budget'] == 300
    assert row['old_correct'] is True and row['gold'] == '81' and row['cells'] == ['online:16384', 'offline:100']
    assert row['trace_tokens'] <= 300 and row['termination'] in ('natural', 'budget')
    assert row['seed'] == (18 if name == 'plain_s18' else 17)
    assert row['room'] == 300 and row['input_tokens'] > 0 and row['text'].startswith(row['starts_with'])
    assert row['receiver_alone'] is None and row['provider_alone'] is None  # no solo results were passed


def test_full_budget_is_what_is_left_of_the_context(tmp_path, models):
    req = cal.requests(cells(tmp_path, models))[0]
    row = cal.ask(models, CFG, req, 'sofar', 'full')
    assert row['budget'] == 'full' and 0 < row['room'] <= t.CFG['full_thinking_tokens']
    assert row['trace_tokens'] <= row['room']


def test_another_seed_changes_only_the_seed(tmp_path, models, monkeypatch):
    req = cal.requests(cells(tmp_path, models))[0]
    seen = []
    real = study.solve
    monkeypatch.setattr(study, 'solve', lambda *a, **k: seen.append(real(*a, **k)) or seen[-1])
    cal.ask(models, CFG, req, 'plain', 300)
    pinned = study.ctl.solve
    cal.ask(models, CFG, req, 'plain_s18', 300)
    first, second = (r['stages'][0] for r in seen)
    assert first['prompt'] == second['prompt'] == req['cell']['screened_ref']['prompt']
    assert first['sampling'] == second['sampling'] and first['seed'] == req['cell']['screened_ref']['seed']
    assert second['seed'] == study.case_seed(18, t.ITEM['id'], models[LARGE].spec.key) != first['seed']
    assert study.ctl.solve is pinned  # the pinned solver is put back


@pytest.mark.parametrize('name', ['external', 'external_first'])
def test_external_shows_the_reasoning_as_another_models_attempt(tmp_path, models, name):
    for req in (cal.requests(cells(tmp_path, models))[0], cal.requests(cells(tmp_path, models))[3]):
        provider = req['cell']['provider']
        seen = []
        real = study.solve
        study.solve = lambda *a, **k: seen.append(real(*a, **k)) or seen[-1]
        try:
            row = cal.ask(models, CFG, req, name, 300)
        finally:
            study.solve = real
        prompt = seen[0]['stages'][0]['prompt']
        head = prompt.split('<think>\n')[0]
        assert prompt.count('<think>\n') == 1
        if name == 'external':
            assert prompt.endswith('<think>\n')  # the thinking starts empty
        else:  # the thinking holds the opening of the check only, none of the provider's reasoning
            assert prompt.endswith('<think>\nRather than starting over, let me check the given reasoning and continue '
                                   'from where it stops. Checking the given reasoning, first,\n')
            assert req['text'] not in prompt.split('<think>\n')[1]
        assert '--- reasoning so far ---\n' + req['text'] + '\n--- end of the reasoning so far ---' in head
        assert ('smaller model (Qwen3-4B)' in head and 'it may contain a mistake' in head) == (provider == SMALL)
        assert ('larger model (Qwen3-8B)' in head and 'most likely right' in head) == (provider == LARGE)
        assert 'it may stop partway' in head and 'your thinking' not in head
        assert head.index(req['cell']['item']['question']) < head.index('--- reasoning so far') < head.index('Return a single integer')
        assert row['prompt_sha'] == rs.sha_text(prompt) and row['seed'] == 17


def test_ask_refuses_a_request_that_changed_more_than_the_cue(tmp_path, models):
    req = cal.requests(cells(tmp_path, models))[0]
    ref = req['cell']['screened_ref']
    req['cell']['screened_ref'] = dict(ref, prompt=ref['prompt'].replace('Find', 'Seek'))
    with pytest.raises(RuntimeError, match='more than the cue'):
        cal.ask(models, CFG, req, 'sofar', 300)


def test_ask_records_a_request_that_does_not_fit(tmp_path, models, monkeypatch):
    req = cal.requests(cells(tmp_path, models))[0]
    monkeypatch.setattr(study, 'solve', lambda *a, **k: dict(status='unavailable', cause='too long', stages=[],
                                                              evaluation={}, flags=[], seconds=0.1,
                                                              additional_trace=None, observations=[]))
    row = cal.ask(models, CFG, req, 'sofar', 300)
    assert row['termination'] == 'not_sent' and row['correct'] is False and row['cause'] == 'too long'


def test_summary_counts_kept_gained_and_lost():
    def row(correct, old, tokens, end='natural'):
        return dict(candidate='sofar', group='right_track', provider=SMALL, correct=correct, old_correct=old,
                    trace_tokens=tokens, termination=end)
    out = cal.summarize([row(True, True, 10), row(False, True, 6000, 'budget'), row(True, False, 0)])
    assert out == [dict(candidate='sofar', group='right_track', provider=SMALL, n=3, correct=2,
                        plain_continuation_correct=2, receiver_alone_correct=0, gained=1, lost=1,
                        median_added_tokens=10, max_added_tokens=6000, hit_cap=1, no_added_thought=1)]


def test_run_saves_each_row_and_resumes(tmp_path, models, monkeypatch):
    made = cells(tmp_path, models)
    monkeypatch.setattr(cal, 'STORE', tmp_path/'calibration')
    monkeypatch.setattr(rs, 'prepare', lambda: (None, CFG, None, None, None, made))
    monkeypatch.setattr(rs, 'baseline_rows', lambda: {})
    monkeypatch.setattr(rc, 'load_models', lambda cfg: (models, {SMALL: 1.0, LARGE: 1.0}))
    monkeypatch.setattr(cal.base, 'BASE', tmp_path)
    monkeypatch.setattr(MockBackend, 'close', lambda self: None, raising=False)
    calls = []
    real = study.solve
    monkeypatch.setattr(study, 'solve', lambda *a, **k: calls.append(a[3]) or real(*a, **k))
    cal.run('probe', ['plain', 'sofar'], 3)
    assert calls == [300] * 8  # four unique requests for each of the two candidates
    saved = study.read_json(cal.result_file('probe', 'sofar'))
    assert len(saved['rows']) == 4 and saved['cue'] == cal.CANDIDATES['sofar']['cue'] and saved['summary']
    assert study.read_json(tmp_path/'calibration'/'status.json')['state'] == 'completed'
    cal.run('probe', ['plain', 'sofar'], 3)
    assert len(calls) == 8  # saved rows are not measured again
    cal.run('outcome', ['sofar'], None, ['finished_wrong'])
    assert calls[8:] == ['full', 'full']  # only the group that was asked for
    cal.run('outcome', ['sofar'], None)
    assert calls[8:] == ['full'] * 3      # the right_track request is added; no midway in the outcome stage
    assert [r['group'] for r in study.read_json(cal.result_file('outcome', 'sofar'))['rows']] == [
        'finished_wrong', 'finished_wrong', 'right_track']
    cal.run('outcome', ['first'], None, ['finished_wrong'], ['aime2025/test/99'] + [made[0]['item']['id']])
    first = study.read_json(cal.result_file('outcome', 'first'))['rows']
    assert first and {r['item'] for r in first} == {made[0]['item']['id']}  # only the items that were asked for
    assert len(first) == sum(r['item'] == made[0]['item']['id'] and r['group'] == 'finished_wrong'
                             for r in study.read_json(cal.result_file('outcome', 'sofar'))['rows'])
    with pytest.raises(RuntimeError, match='no request is left'):
        cal.run('outcome', ['first'], None, ['finished_wrong'], ['aime2025/test/99'])
    with pytest.raises(RuntimeError, match='unknown stage or candidate'):
        cal.run('probe', ['nope'], 3)
    with pytest.raises(RuntimeError, match='does not run that group'):
        cal.run('outcome', ['sofar'], None, ['midway'])


def test_alone_is_the_question_with_an_empty_thinking_and_the_full_budget(models):
    seen = []
    real = study.solve
    study.solve = lambda *a, **k: seen.append((a, real(*a, **k))) or seen[-1][1]
    try:
        first = cal.alone(models, CFG, t.ITEM, LARGE, 17, dict(correct=True, tokens='9'))
        second = cal.alone(models, CFG, t.ITEM, LARGE, 18)
    finally:
        study.solve = real
    (args, res), (_, other_res) = seen
    assert args[3] == 'full' and args[4] == ''
    sent, resent = res['stages'][0], other_res['stages'][0]
    assert sent['prompt'].endswith('<think>\n') and sent['prompt'].count('<think>\n') == 1
    assert t.ITEM['question'] in sent['prompt'] and sent['prompt'] == resent['prompt']
    assert sent['seed'] == study.case_seed(17, t.ITEM['id'], models[LARGE].spec.key)
    assert resent['seed'] == study.case_seed(18, t.ITEM['id'], models[LARGE].spec.key) != sent['seed']
    assert first['model'] == LARGE and first['seed'] == 17 and first['reported_seed_17'] == dict(correct=True, tokens='9')
    assert second['seed'] == 18 and second['reported_seed_17'] is None and second['gold'] == '81'
    assert 0 < first['room'] <= t.CFG['full_thinking_tokens'] and first['trace_tokens'] <= first['room']
    assert first['prompt_sha'] == rs.sha_text(sent['prompt'])


def test_alone_baseline_reads_what_the_receiver_did_alone():
    baseline = {('aime2025/test/10', SMALL, 'online', 8192): dict(solo_full_correct='True', solo_full_tokens='23374'),
                ('aime2025/test/10', LARGE, 'online', 8192): dict(solo_full_correct='False', solo_full_tokens='31000')}
    assert cal.alone_baseline(baseline) == {(LARGE, 'aime2025/test/10'): dict(correct=True, tokens='23374'),
                                            (SMALL, 'aime2025/test/10'): dict(correct=False, tokens='31000')}


def test_run_alone_saves_each_row_and_resumes(tmp_path, models, monkeypatch):
    monkeypatch.setattr(cal, 'STORE', tmp_path/'calibration')
    monkeypatch.setattr(rs, 'prepare', lambda: ({'aime2025': [t.ITEM]}, CFG, None, None, None, []))
    monkeypatch.setattr(rs, 'baseline_rows', lambda: {(t.ITEM['id'], SMALL, 'online', 8192):
                                                      dict(solo_full_correct='True', solo_full_tokens='12')})
    monkeypatch.setattr(rc, 'load_models', lambda cfg: (models, {SMALL: 1.0, LARGE: 1.0}))
    monkeypatch.setattr(cal.base, 'BASE', tmp_path)
    monkeypatch.setattr(MockBackend, 'close', lambda self: None, raising=False)
    calls = []
    real = study.solve
    monkeypatch.setattr(study, 'solve', lambda *a, **k: calls.append(a[0].spec.key) or real(*a, **k))
    cal.run_alone([t.ITEM['id']], [LARGE], [17, 18])
    saved = study.read_json(tmp_path/'calibration'/'alone.json')
    assert [(r['model'], r['seed']) for r in saved['rows']] == [(LARGE, 17), (LARGE, 18)] and saved['budget'] == 'full'
    assert saved['rows'][0]['reported_seed_17'] == dict(correct=True, tokens='12')
    assert study.read_json(tmp_path/'calibration'/'status.json')['state'] == 'completed'
    cal.run_alone([t.ITEM['id']], [LARGE, SMALL], [17, 18, 19])
    assert len(calls) == 6 and calls[2:] == [models[LARGE].spec.key] + [models[SMALL].spec.key] * 3
    with pytest.raises(RuntimeError, match='unknown item or model'):
        cal.run_alone(['aime2025/test/99'], [LARGE], [17])
