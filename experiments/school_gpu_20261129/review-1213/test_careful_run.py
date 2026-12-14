"""CPU-only checks for careful_run.py against the pinned 8fbd2d07 library (mock models, no GPU).

    URP_FOLLOWUP_LIBRARY=<8fbd2d07 checkout>/src python -m pytest -q -p no:cacheprovider review-1213/test_careful_run.py
"""
import fcntl
import os

import pytest

if not os.environ.get('URP_FOLLOWUP_LIBRARY'):
    pytest.skip('needs the pinned 8fbd2d07 library in URP_FOLLOWUP_LIBRARY', allow_module_level=True)

import test_gate_run as tr
from test_gate_run import bench, models  # noqa: F401  (fixtures)

import careful_run as cr

gr, rs, study, cal = cr.gr, cr.rs, cr.study, cr.cal
SMALL, LARGE, AIME, CFG = tr.SMALL, tr.LARGE, tr.AIME, tr.CFG
t = tr.t


@pytest.fixture
def desk(bench, tmp_path):
    """The reviewed records of both receivers beside gate_run.py's records of the bench."""
    bench.reviewed = {m: cr.Reviewed(tmp_path/'careful'/m, 'careful-fp') for m in study.MODEL_KEYS}
    for m in study.MODEL_KEYS:
        (tmp_path/'careful'/m).mkdir(parents=True)
    return bench


def go(desk, receiver, name='user', **more):
    return cr.work(desk.reviewed[receiver], desk.store[receiver], desk.models, CFG, AIME, desk.cells, receiver, name,
                   **more)


def test_the_cues_are_the_wording_of_the_feedback_by_provider():
    assert cr.CUES['user'] is cal.BODY and set(cr.CUES['user']) == {SMALL, LARGE}
    small, large = cr.CUES['user'][SMALL], cr.CUES['user'][LARGE]
    assert small.startswith('\n\nBefore continuing, let me first check whether the reasoning so far')
    assert 'because it may contain a mistake' in small and 'briefly check' not in small
    assert 'briefly check' in large and 'it is most likely right' in large
    for text in (small, large):
        assert 'If it is right, I will take it over as it is and continue from where it stopped.' in text
        assert text.endswith('redo the reasoning from there, and then give the answer.')
    assert cr.CUES['first'][SMALL] == small + ' Checking the reasoning so far, first,'
    assert cr.cue_digest('user') != cr.cue_digest('first')
    with pytest.raises(RuntimeError, match='unknown cue'):
        cr.cue_digest('v9')


def test_one_solo_run_per_item_and_one_reviewed_request_per_prefix(desk):
    done = go(desk, LARGE)
    assert done == dict(items=1, requests=3, generated=dict(alone=1, reviewed=3), failures=[])
    cue = cr.CUES['user'][SMALL]  # the 8B receives reasoning of the 4B
    assert [(s['model'], s['budget'], s['prefix']) for s in desk.solved] == [
        (LARGE, 'full', ''), (LARGE, 'full', t.SCREENED + cue), (LARGE, 'full', 'An early online prefix' + cue),
        (LARGE, 'full', 'Half of a line of' + cue)]
    assert desk.probes == []
    again = go(desk, LARGE)
    assert again['generated'] == {} and len(desk.solved) == 4  # records are kept
    small = go(desk, SMALL)
    assert small == dict(items=1, requests=1, generated=dict(alone=1, reviewed=1), failures=[])
    assert desk.solved[-1]['prefix'] == 'The larger model began with' + cr.CUES['user'][LARGE]
    status = study.read_json(desk.reviewed[SMALL].root/'status.json')
    assert status['state'] == 'running' and status['task'] == 'reviewed offline:25' and status['cue'] == 'user'
    with pytest.raises(RuntimeError, match='unknown item'):
        go(desk, LARGE, only=['aime2025/test/99'])
    with pytest.raises(RuntimeError, match='unknown task'):
        go(desk, LARGE, tasks=('continued',))


def test_the_request_ends_at_the_last_character_of_the_cue(desk):
    pinned = gr.ctl.think_prompt
    go(desk, LARGE)
    assert gr.ctl.think_prompt is pinned
    alone, cut, whole, half = (s['res']['stages'][0] for s in desk.solved)
    cue = cr.CUES['user'][SMALL]
    assert alone['prompt'].endswith('<think>\n') and cut['prompt'] == alone['prompt'] + t.SCREENED + cue
    assert whole['prompt'] == alone['prompt'] + 'An early online prefix' + cue  # no line break after the cue either
    assert half['prompt'] == alone['prompt'] + 'Half of a line of' + cue
    assert all(s['res']['stages'][0]['seed'] == alone['seed'] for s in desk.solved)
    row = desk.reviewed[LARGE].read(cr.key_of('user', AIME, t.ITEM['id'], LARGE, rs.sha_text(t.SCREENED)))
    res = desk.solved[1]['res']
    assert row['sent'] and row['receiver'] == LARGE and row['provider'] == SMALL and row['seed'] == 17
    assert row['cells'] == ['online:16384', 'offline:100'] and row['screening'] == 'cut' and row['prefix_tokens'] == 7
    assert row['prefix_sha'] == rs.sha_text(t.SCREENED) and row['prefix_tail'] == t.SCREENED[-300:]
    assert (row['cue'], row['cue_text'], row['seam'], row['received']) == ('user', cue, 'direct', 'direct')
    assert row['prompt_sha'] == rs.sha_text(cut['prompt']) and row['text'] == res['additional_trace']['text']
    assert row['output_tokens'] == res['stages'][0]['generation']['output_tokens'] and row['seconds'] == res['seconds']
    assert row['correct'] == bool(res['status'] == 'completed' and res['evaluation'].get('correct'))
    assert row['written_by'] == study.sha(cr.HERE/'careful_run.py') and row['protocol'] == 'careful-fp'
    kept = desk.reviewed[LARGE].read(cr.key_of('user', AIME, t.ITEM['id'], LARGE, rs.sha_text('An early online prefix')))
    assert kept['received'] == 'newline' and kept['seam'] == 'direct' and kept['screening'] == 'keep'
    # the solo run is gate_run.py's record, in its store; no plain continuation is written
    solo = desk.store[LARGE].read('alone', gr.keys_of(AIME, t.ITEM['id'], LARGE)['alone'])
    assert solo['sent'] and solo['prompt_sha'] == rs.sha_text(alone['prompt']) and solo['protocol'] == 'generation-fp'
    assert solo['written_by'] == study.sha(cr.HERE/'gate_run.py')
    assert desk.store[LARGE].read('continued', gr.keys_of(AIME, t.ITEM['id'], LARGE,
                                                          rs.sha_text(t.SCREENED))['continued']) is None


def test_a_saved_solo_run_is_not_generated_again_and_tasks_choose(desk):
    gr.work(desk.store[LARGE], desk.models, CFG, AIME, desk.cells, LARGE, tasks=('alone',))
    assert len(desk.solved) == 1
    done = go(desk, LARGE)
    assert done['generated'] == dict(reviewed=3) and len(desk.solved) == 4
    only_solo = go(desk, SMALL, tasks=('alone',))
    assert only_solo['generated'] == dict(alone=1) and desk.solved[-1]['prefix'] == ''


def test_each_cue_has_records_of_its_own(desk):
    go(desk, LARGE)
    other_cue = go(desk, LARGE, 'first')
    assert other_cue['generated'] == dict(reviewed=3)  # the solo run is there already
    assert desk.solved[-1]['prefix'] == 'Half of a line of' + cr.CUES['first'][SMALL]
    a, b = (cr.key_of(n, AIME, 'i', LARGE, 'p') for n in ('user', 'first'))
    assert a != b and a[:3] == ('reviewed', 'user', cr.cue_digest('user'))
    assert len({cr.key_of('user', *k) for k in ((AIME, 'i', LARGE, 'p'), ('mmlupro', 'i', LARGE, 'p'),
                                                (AIME, 'j', LARGE, 'p'), (AIME, 'i', SMALL, 'p'),
                                                (AIME, 'i', LARGE, 'q'))}) == 5


def test_failures_are_listed_and_several_in_a_row_stop_the_run(desk, monkeypatch):
    real, calls = gr.generate, []

    def flaky(models, cfg, item, receiver, prefix, ref=None, seam='newline'):
        calls.append(prefix)
        if prefix.startswith('An early online prefix'):
            raise RuntimeError('receiver request is not the question with the prefix in the open thinking')
        return real(models, cfg, item, receiver, prefix, ref, seam)
    monkeypatch.setattr(gr, 'generate', flaky)
    done = go(desk, LARGE)
    assert done['generated'] == dict(alone=1, reviewed=2) and len(calls) == 4  # the other requests still run
    (failure,) = done['failures']
    assert failure['task'] == 'reviewed online:8192' and 'not the question' in failure['error']
    assert desk.reviewed[LARGE].read(cr.key_of('user', AIME, t.ITEM['id'], LARGE,
                                               rs.sha_text('An early online prefix'))) is None

    def broken(*a, **k):
        raise RuntimeError('CUDA out of memory')
    monkeypatch.setattr(gr, 'generate', broken)
    monkeypatch.setattr(gr, 'MAX_FAILURES_IN_A_ROW', 2)
    with pytest.raises(RuntimeError, match='several requests failed in a row'):
        go(desk, SMALL)


def test_the_plan_names_the_wording_and_binds_gate_run(monkeypatch):
    p, fingerprint = cr.plan('user')
    assert p['cue'] == 'user' and p['wording'] == cr.CUES['user'] and p['version'] == cr.VERSION
    assert set(p['files']) == set(cr.PINNED) and set(gr.PINNED) < set(cr.PINNED)
    assert 'review-1213/gate_run.py' in cr.PINNED and 'review-1209/calibrate_review.py' in cr.PINNED
    assert all('careful_run' not in n for n in cr.PINNED)
    assert cr.plan('user')[1] == fingerprint and cr.plan('first')[1] != fingerprint
    assert cr.folder_of('user').name == 'careful-user' and cr.folder_of('user').parent == cr.HERE
    monkeypatch.setattr(cr, 'VERSION', cr.VERSION + 1)
    assert cr.plan('user')[1] != fingerprint


def test_run_holds_both_worker_locks_and_shares_the_gpu_lock(bench, tmp_path, monkeypatch):
    monkeypatch.setattr(gr, 'cells_of', lambda dataset: ({AIME: t.CFG, 'mmlupro': t.CFG}, bench.cells))
    monkeypatch.setattr(gr.base, 'BASE', tmp_path)
    monkeypatch.setattr(tr.MockBackend, 'close', lambda self: None, raising=False)
    loaded, held = [], []
    home, solo = tmp_path/'careful-user', tmp_path/'main'

    def load(configs, keys):
        loaded.append(keys)
        with (tmp_path/'.controlled-pilot.lock').open('a') as other:
            fcntl.flock(other, fcntl.LOCK_SH | fcntl.LOCK_NB)  # another receiver can run beside this one
            fcntl.flock(other, fcntl.LOCK_UN)
        for name, lock in (('this run', home/LARGE/'worker.lock'), ('gate_run of this receiver', solo/LARGE/'worker.lock')):
            with lock.open('a') as same:
                try:
                    fcntl.flock(same, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    held.append(name)
        return {k: bench.models[k] for k in keys}, {k: 1.5 for k in keys}
    monkeypatch.setattr(gr, 'load', load)
    cr.run(LARGE, 'user', (AIME,), None, home, solo)
    assert loaded == [[LARGE]] and held == ['this run', 'gate_run of this receiver']
    manifest = study.read_json(home/'protocol.json')
    plan, fingerprint = cr.plan('user')
    assert manifest == dict(plan=plan, fingerprint=fingerprint)
    status = study.read_json(home/LARGE/'status.json')
    assert status['state'] == 'completed' and status['done'][AIME]['generated'] == dict(alone=1, reviewed=3)
    assert status['cue'] == 'user'
    # gate_run.py reads the solo record this run wrote into its store
    main = gr.records(solo, LARGE)
    assert main.read('alone', gr.keys_of(AIME, t.ITEM['id'], LARGE)['alone'])['sent']
    cr.run(LARGE, 'user', (AIME,), [9], home, solo)  # the records are served again
    assert study.read_json(home/LARGE/'status.json')['state'] == 'part_done' and len(bench.solved) == 4
    with pytest.raises(RuntimeError, match='use a new folder'):
        cr.run(LARGE, 'first', (AIME,), None, home, solo)  # another cue does not go into this folder
    with pytest.raises(RuntimeError, match='unknown receiver or dataset'):
        cr.run('qwen3_14b', 'user', (AIME,), None, home, solo)
