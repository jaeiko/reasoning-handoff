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


def test_sample_takes_the_hand_read_cases_first(tmp_path, models):
    items = [dict(t.ITEM, id='aime2025/test/%d' % i) for i in (0, 9, 4, 20)]
    reqs = cal.requests([keep(SMALL, 'offline', 100, 'Finished %d.' % n, item=i) for n, i in enumerate(items)]
                        + [keep(LARGE, 'offline', 100, 'Large %d.' % n, item=i) for n, i in enumerate(items)])
    picked = cal.sample(reqs, 2)
    assert [(r['cell']['provider'], r['cell']['item']['id']) for r in picked] == [
        (SMALL, 'aime2025/test/9'), (SMALL, 'aime2025/test/20'), (LARGE, 'aime2025/test/0'), (LARGE, 'aime2025/test/9')]
    assert len(cal.sample(reqs, None)) == 8


def test_note_goes_between_the_task_and_the_answer_format():
    asked = cal.with_note(t.ITEM, cal.NOTE[SMALL])
    prompt = study.question_prompt(asked, 3)
    assert prompt.index(t.ITEM['question']) < prompt.index('Note: the reasoning already') < prompt.index('Return a single integer')
    assert cal.with_note(t.ITEM, '') is t.ITEM


def test_candidates_keep_the_users_wording_and_differ_by_provider():
    for name in ('sofar', 'verdict'):
        small, large = cal.CANDIDATES[name]['cue'][SMALL], cal.CANDIDATES[name]['cue'][LARGE]
        for cue in (small, large):
            assert 'heading in the right direction for this problem' in cue
            assert 'take it over as it is and continue from where it stopped' in cue
            assert 'work out where it went wrong, redo the reasoning from there' in cue
            assert 'each step carefully' not in cue and 'against the problem, first' not in cue
            assert not cue.rstrip().endswith('.')  # an ended sentence made the receiver stop thinking
        assert 'most likely right' in large and 'most likely right' not in small
    assert cal.CANDIDATES['plain'] == dict(cue=cal.NONE, note=cal.NONE)
    assert cal.CANDIDATES['v3']['cue'] == rc.CUES


@pytest.mark.parametrize('name', sorted(n for n in cal.CANDIDATES if n != 'external'))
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


def test_external_shows_the_reasoning_as_another_models_attempt(tmp_path, models):
    for req in (cal.requests(cells(tmp_path, models))[0], cal.requests(cells(tmp_path, models))[3]):
        provider = req['cell']['provider']
        seen = []
        real = study.solve
        study.solve = lambda *a, **k: seen.append(real(*a, **k)) or seen[-1]
        try:
            row = cal.ask(models, CFG, req, 'external', 300)
        finally:
            study.solve = real
        prompt = seen[0]['stages'][0]['prompt']
        head = prompt.split('<think>\n')[0]
        assert prompt.endswith('<think>\n') and prompt.count('<think>\n') == 1  # the thinking starts empty
        assert '--- reasoning so far ---\n' + req['text'] + '\n--- end of the reasoning so far ---' in head
        assert ('smaller model (Qwen3-4B)' in head) == (provider == SMALL)
        assert ('larger model (Qwen3-8B)' in head and 'most likely right' in head) == (provider == LARGE)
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
                        plain_continuation_correct=2, gained=1, lost=1, median_added_tokens=10,
                        max_added_tokens=6000, hit_cap=1, no_added_thought=1)]


def test_run_saves_each_row_and_resumes(tmp_path, models, monkeypatch):
    made = cells(tmp_path, models)
    monkeypatch.setattr(cal, 'STORE', tmp_path/'calibration')
    monkeypatch.setattr(rs, 'prepare', lambda: (None, CFG, None, None, None, made))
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
    cal.run('outcome', ['sofar'], None)
    assert calls[8:] == [8000, 12000, 12000]  # no midway requests in the outcome stage
    with pytest.raises(RuntimeError, match='unknown stage or candidate'):
        cal.run('probe', ['nope'], 3)
