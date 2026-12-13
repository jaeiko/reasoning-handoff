"""CPU-only checks for resume_fixed.py: the command, the environment, the locks. Nothing is generated.

    python -m pytest -q -p no:cacheprovider review-1213/test_resume_fixed.py
"""
import fcntl
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import resume_fixed as rf


@pytest.fixture
def server(tmp_path, monkeypatch):
    study = tmp_path/'study'
    stage = study/'priority-1129'/'stages'/rf.PHASE
    stage.mkdir(parents=True)
    (tmp_path/'gpu_environment.json').write_text(json.dumps({'DEVICE_ORDER': 'bus'}))
    (stage/'status.json').write_text(json.dumps({'finished': False, 'rows': 1134}))
    for name, value in dict(STUDY=study, ROOT=tmp_path, SCHOOL=tmp_path/'school', QUEUE=study/'priority-1129',
                            LEGACY=tmp_path/'legacy', GPU_LOCK=tmp_path/'gpu.lock').items():
        monkeypatch.setattr(rf, name, value)
    return SimpleNamespace(root=tmp_path, status=stage/'status.json')


def finishing(server, calls, code=0, rows=rf.ROWS):
    def run(argv, **options):
        calls.append((argv, options))
        with rf.GPU_LOCK.open('a') as other:  # the three locks are held while the phase runs
            with pytest.raises(BlockingIOError):
                fcntl.flock(other, fcntl.LOCK_EX | fcntl.LOCK_NB)
        server.status.write_text(json.dumps({'finished': rows == rf.ROWS, 'rows': rows}))
        return SimpleNamespace(returncode=code)
    return run


def test_runs_the_supervisors_command_for_this_phase_only(server):
    calls = []
    assert rf.main(finishing(server, calls)) == 0
    (argv, options), = calls
    assert argv == [sys.executable, '-u', str(server.root/'school'/'b_only_run.py'), 'phase', 'fixed_receiver_on']
    assert options['cwd'] == server.root/'school'
    env = options['env']
    assert env['DEVICE_ORDER'] == 'bus'
    assert env['PYTHONPATH'] == env['URP_FOLLOWUP_LIBRARY'] == str(server.root/'legacy'/'src')


def test_a_held_lock_stops_it_before_anything_runs(server):
    calls = []
    with rf.GPU_LOCK.open('a') as other:
        fcntl.flock(other, fcntl.LOCK_EX)
        with pytest.raises(BlockingIOError):
            rf.main(finishing(server, calls))
    assert not calls


def test_a_finished_phase_is_not_started_again(server):
    server.status.write_text(json.dumps({'finished': True, 'rows': rf.ROWS}))
    calls = []
    assert rf.main(finishing(server, calls)) == 0
    assert not calls


def test_an_unfinished_or_failed_phase_is_reported(server):
    assert rf.main(finishing(server, [], rows=1200)) == 1
    assert rf.main(finishing(server, [], code=3)) == 3
