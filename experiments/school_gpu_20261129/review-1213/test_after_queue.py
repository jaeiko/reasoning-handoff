import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import after_queue as aq


class Proc:
    def __init__(self, code):
        self.code = code

    def wait(self):
        return self.code


@pytest.fixture
def desk(tmp_path, monkeypatch):
    hr = tmp_path/'hr'
    v7 = hr/'v7'
    here = v7/'review-1213'
    out = here/'after-queue'
    out.mkdir(parents=True)
    (hr/'gpu_environment.json').write_text(json.dumps({'HF_HOME': '/cache', 'HF_HUB_OFFLINE': '1'}))
    for name, value in (('HERE', here), ('V7', v7), ('PRIORITY', v7/'priority-1129'), ('OUT', out),
                        ('STOP', out/'stop'), ('POLL', 0)):
        monkeypatch.setattr(aq, name, value)
    monkeypatch.setattr(aq.time, 'sleep', lambda s: None)
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '1')
    calls = []
    plan = {'codes': {}, 'states': {}}

    def launch(chain, name, argv, cwd, env):
        calls.append(dict(name=name, argv=[str(a) for a in argv], cwd=Path(cwd), env=env))
        code = plan['codes'].get(name, 0)
        states = plan['states'].get(name, ['completed'])
        state = states.pop(0) if len(states) > 1 else states[0]
        model = argv[-1]
        if state and model in aq.MODELS:
            store = {'close-replay': 'steps-v6-close'}.get(name.rsplit('-', 1)[0])
            store = store or argv[-2] + '-close'
            root = here/store/model
            root.mkdir(parents=True, exist_ok=True)
            (root/'status.json').write_text(json.dumps({'state': state}))
        return Proc(code)

    monkeypatch.setattr(aq, 'launch', launch)
    return dict(here=here, v7=v7, out=out, calls=calls, plan=plan, hr=hr)


def completed_followup_more(here, states=('completed', 'completed_with_failures')):
    for m, state in zip(aq.MODELS, states):
        (here/'followup-more-1227'/m).mkdir(parents=True, exist_ok=True)
        (here/'followup-more-1227'/m/'status.json').write_text(json.dumps({'state': state}))


def test_per_card_runs_both_models_then_only_the_unfinished_one(desk):
    desk['plan']['states']['close-replay-qwen3_8b'] = ['completed_with_failures', 'completed']
    chain = aq.Chain(desk['out'])
    roots = {m: desk['here']/'steps-v6-close'/m for m in aq.MODELS}
    assert aq.per_card(chain, 'close-replay', 'close_replay.py', ['run'], roots)
    names = [c['name'] for c in desk['calls']]
    assert names == ['close-replay-qwen3_4b', 'close-replay-qwen3_8b', 'close-replay-qwen3_8b']
    first = desk['calls'][0]
    assert first['argv'][1:] == ['-u', str(desk['here']/'close_replay.py'), 'run', 'qwen3_4b']
    assert first['cwd'] == desk['v7']
    assert 'CUDA_VISIBLE_DEVICES' not in first['env'] and first['env']['HF_HUB_OFFLINE'] == '1'
    assert chain.status['steps']['close-replay']['state'] == 'completed'


def test_per_card_gives_up_after_two_tries_and_says_which(desk):
    desk['plan']['codes']['close-replay-qwen3_4b'] = 1
    chain = aq.Chain(desk['out'])
    roots = {m: desk['here']/'steps-v6-close'/m for m in aq.MODELS}
    assert not aq.per_card(chain, 'close-replay', 'close_replay.py', ['run'], roots)
    assert [c['name'] for c in desk['calls']].count('close-replay-qwen3_4b') == 2
    assert chain.status['steps']['close-replay']['left'] == ['qwen3_4b']
    assert chain.status['steps']['close-replay']['state'] == 'incomplete'


def test_wait_holds_while_a_watched_process_lives_or_a_card_is_in_use(desk, monkeypatch):
    alive = [True, False, False, False]  # the watched process, at each look
    used = iter([{0: 100, 1: 100}, {0: 16000, 1: 100}, {0: 100, 1: 100}, {0: 100, 1: 100}])
    seen = []

    def look():
        seen.append(1)
        return next(used)

    monkeypatch.setattr(aq, 'cards', look)
    monkeypatch.setattr(aq, 'started_at', lambda pid: '77' if alive[len(seen)] else None)
    chain = aq.Chain(desk['out'])
    assert aq.wait_for_cards(chain, {121786: '77', 121788: None})
    assert len(seen) == 4  # busy, busy card, empty, empty again


def test_wait_survives_a_failing_nvidia_smi(desk, monkeypatch):
    looks = iter([aq.subprocess.CalledProcessError(1, 'nvidia-smi'), {0: 1, 1: 1}, {0: 1, 1: 1}])

    def look():
        item = next(looks)
        if isinstance(item, Exception):
            raise item
        return item

    monkeypatch.setattr(aq, 'cards', look)
    chain = aq.Chain(desk['out'])
    assert aq.wait_for_cards(chain, {})


def test_stop_file_ends_the_wait(desk, monkeypatch):
    monkeypatch.setattr(aq, 'cards', lambda: {0: 1, 1: 1})
    aq.STOP.write_text('')
    chain = aq.Chain(desk['out'])
    assert not aq.wait_for_cards(chain, {})
    assert chain.status['state'] == 'stopped'


class Checkpoint:
    def __init__(self):
        self.calls = []

    def verify(self, main, saved):
        self.calls.append('verify')
        return {'records': 1833}

    def finish_pause(self, main, saved):
        self.calls.append('finish_pause')


def judge_desk(desk, monkeypatch, checks=None, complete=True, audit=True):
    main = desk['hr']/'runs'/'main'
    main.mkdir(parents=True)
    ck = Checkpoint()
    plan = dict(checkpoint=ck, judge=desk['hr']/'judge', main=main, saved=1833, done=1833, complete=False,
                checks=checks or dict(checkout_at_pin=True, cases=True, same_packages=True))
    monkeypatch.setattr(aq, 'judge_plan', lambda: plan)
    monkeypatch.setattr(aq, 'gpu_lock_free', lambda: True)
    inner = aq.launch

    def launch(chain, name, argv, cwd, env):
        proc = inner(chain, name, argv, cwd, env)
        if name == 'judge' and proc.code == 0 and complete:
            (main/'complete.json').write_text(json.dumps({'records': aq.JUDGE_CASES}))
        if name == 'judge-audit' and audit:
            (main/'audit.json').write_text(json.dumps({'records': aq.JUDGE_CASES}))
        return proc

    monkeypatch.setattr(aq, 'launch', launch)
    return ck, plan


def test_judge_resumes_as_the_priority_queue_did(desk, monkeypatch):
    ck, plan = judge_desk(desk, monkeypatch)
    chain = aq.Chain(desk['out'])
    assert aq.judge(chain)
    run, audit = desk['calls']
    assert run['argv'][1:] == ['-u', str(aq.PRIORITY/'judge_entry.py'), 'run', str(plan['main'])]
    assert audit['argv'][1:] == ['-u', '-m', 'handoff.finishable_study', 'audit', str(plan['main'])]
    for call in (run, audit):
        assert call['cwd'] == plan['judge']
        assert call['env']['PYTHONPATH'] == str(plan['judge']/'src')
        assert call['env']['URP_FOLLOWUP_LIBRARY'] == str(desk['hr']/'offline-boundary-timing-1127'/'source'/'src')
        assert call['env']['HF_HOME'] == '/cache' and 'CUDA_VISIBLE_DEVICES' not in call['env']
    assert ck.calls == ['finish_pause', 'verify', 'verify']
    assert chain.status['steps']['judge']['state'] == 'completed'


def test_judge_refuses_a_changed_checkout(desk, monkeypatch):
    judge_desk(desk, monkeypatch, checks=dict(checkout_at_pin=False, cases=True, same_packages=True))
    chain = aq.Chain(desk['out'])
    assert not aq.judge(chain)
    assert desk['calls'] == [] and chain.status['steps']['judge']['state'] == 'refused'


def test_judge_tries_three_times_then_stops(desk, monkeypatch):
    judge_desk(desk, monkeypatch)
    desk['plan']['codes']['judge'] = 2
    chain = aq.Chain(desk['out'])
    assert not aq.judge(chain)
    assert [c['name'] for c in desk['calls']] == ['judge'] * 3
    assert chain.status['steps']['judge']['state'] == 'failed'


def test_judge_without_complete_json_is_not_audited(desk, monkeypatch):
    judge_desk(desk, monkeypatch, complete=False)
    chain = aq.Chain(desk['out'])
    assert not aq.judge(chain)
    assert [c['name'] for c in desk['calls']] == ['judge']


def test_chain_order_and_isolated_reports(desk, monkeypatch):
    completed_followup_more(desk['here'])
    (desk['here']/'followup_more_report.py').write_text('')
    monkeypatch.setattr(aq, 'wait_for_cards', lambda chain, watched: True)
    judged = []
    monkeypatch.setattr(aq, 'judge', lambda chain: judged.append(1) or True)
    desk['plan']['codes']['report-small-receivers'] = 1
    chain = aq.Chain(desk['out'])
    aq.run(chain, {})
    names = [c['name'] for c in desk['calls']]
    assert names == ['close-replay-qwen3_4b', 'close-replay-qwen3_8b',
                     'close-followup-1227-qwen3_4b', 'close-followup-1227-qwen3_8b',
                     'close-followup-more-1227-qwen3_4b', 'close-followup-more-1227-qwen3_8b',
                     'report-close-replay', 'report-followup-1227', 'report-followup-more-1227',
                     'report-small-receivers', 'summary-followup-1227', 'summary-followup-more-1227']
    follow = desk['calls'][2]
    assert follow['argv'][2:] == [str(desk['here']/'close_followup.py'), 'run', 'followup-1227', 'qwen3_4b']
    assert desk['calls'][-1]['argv'][2:] == [str(desk['here']/'followup_more_report.py'), 'followup-more-1227']
    assert judged == [1] and chain.status['state'] == 'completed'
    assert chain.status['steps']['report-small-receivers']['state'] == 'failed'


@pytest.mark.parametrize('states', [None, ('completed', 'running'), ('failed', 'completed')])
def test_followup_more_is_left_alone_until_both_models_ended(desk, monkeypatch, states):
    if states:
        completed_followup_more(desk['here'], states)
    monkeypatch.setattr(aq, 'wait_for_cards', lambda chain, watched: True)
    monkeypatch.setattr(aq, 'judge', lambda chain: True)
    chain = aq.Chain(desk['out'])
    aq.run(chain, {})
    names = [c['name'] for c in desk['calls']]
    assert not any('followup-more-1227' in n for n in names)
    assert chain.status['steps']['close-followup-more-1227']['state'] == 'skipped'
    assert not any(n.startswith('summary-') for n in names)  # no report script in the desk
    assert chain.status['steps']['summary-followup-1227']['state'] == 'skipped'


def test_stop_file_between_steps(desk, monkeypatch):
    monkeypatch.setattr(aq, 'wait_for_cards', lambda chain, watched: True)
    inner = aq.launch

    def launch(chain, name, argv, cwd, env):
        aq.STOP.write_text('')
        return inner(chain, name, argv, cwd, env)

    monkeypatch.setattr(aq, 'launch', launch)
    monkeypatch.setattr(aq, 'judge', lambda chain: False if chain.stopped() else pytest.fail('judge ran'))
    chain = aq.Chain(desk['out'])
    aq.run(chain, {})
    assert [c['name'] for c in desk['calls']] == ['close-replay-qwen3_4b', 'close-replay-qwen3_8b']
    assert chain.status['state'] == 'stopped'


def test_real_launch_writes_the_log(tmp_path):
    chain = aq.Chain(tmp_path)
    proc = aq.launch(chain, 'echo', [sys.executable, '-c', 'print("hello")'], tmp_path, dict(aq.os.environ))
    assert proc.wait() == 0
    text = (tmp_path/'echo.log').read_text()
    assert '== ' in text and 'hello' in text


def test_started_at_tells_a_reused_pid_apart():
    me = aq.os.getpid()
    assert aq.started_at(me) is not None
    assert aq.started_at(me) == aq.started_at(me)
    assert aq.started_at(2 ** 22 + 7) is None
