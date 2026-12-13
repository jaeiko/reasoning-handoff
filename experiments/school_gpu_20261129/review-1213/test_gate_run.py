"""CPU-only checks for gate_run.py and gate_report.py against the pinned 8fbd2d07 library (mock models, no GPU).

    URP_FOLLOWUP_LIBRARY=<8fbd2d07 checkout>/src python -m pytest -q -p no:cacheprovider review-1213/test_gate_run.py
"""
import fcntl
import math
import os
import sys
from pathlib import Path

import pytest

LIB = os.environ.get('URP_FOLLOWUP_LIBRARY')
if not LIB:
    pytest.skip('needs the pinned 8fbd2d07 library in URP_FOLLOWUP_LIBRARY', allow_module_level=True)
HERE = Path(__file__).resolve().parent
sys.path[:0] = [LIB, str(HERE), str(HERE.parent/'review-1209')]

import gate_branch as gb
import gate_probe as gp
import gate_report as rep
import gate_run as gr
import review_continue as rc
import review_screened as rs
import study
import test_gate_branch as tg
import test_review_screened as t

from handoff.backend import MockBackend

SMALL, LARGE = study.MODEL_KEYS
CFG = tg.CFG
AIME = 'aime2025'
Y, y, N, n = (ord(c) for c in 'YyNn')


@pytest.fixture
def models():
    return {k: MockBackend(study.MODELS[k]) for k in study.MODEL_KEYS}


@pytest.fixture
def bench(tmp_path, models, monkeypatch):
    """Mock models, a forward pass with fixed values, and a list of every receiver request that is solved."""
    monkeypatch.setattr(rc, 'residency', lambda m: dict(models=sorted(m)))
    for spec in gp.PROBES.values():
        monkeypatch.setitem(spec, 'positive', ('Yes', 'yes'))
        monkeypatch.setitem(spec, 'negative', ('No', 'no'))
    probes, solved = [], []

    def forward(model, prompt, chunk, ids):
        probes.append(dict(model=model.spec.key, prompt=prompt))
        values = {Y: math.log(0.5), y: math.log(0.1), N: math.log(0.25), n: math.log(0.05)}
        return dict(logp={i: values[i] for i in ids}, top=Y, top_logp=math.log(0.5),
                    input_tokens=len(prompt.encode('utf-8')), seconds=2.5)
    monkeypatch.setattr(gp, 'next_token', forward)
    cells = tg.cells(tmp_path, models)  # built first: making a screened cell solves its earlier request
    real = study.solve

    def solve(model, item, cfg, budget, prefix=''):
        res = real(model, item, cfg, budget, prefix)
        solved.append(dict(model=model.spec.key, budget=budget, prefix=prefix, res=res))
        return res
    monkeypatch.setattr(study, 'solve', solve)

    class Bench:
        pass
    b = Bench()
    b.cells = cells
    b.store = {m: gr.Records(tmp_path/'run'/m, 'generation-fp', 'probe-fp') for m in study.MODEL_KEYS}
    for m in study.MODEL_KEYS:
        (tmp_path/'run'/m).mkdir(parents=True)
    b.probes, b.solved, b.models, b.root = probes, solved, models, tmp_path/'run'
    return b


def test_the_plan_binds_generated_records_and_probe_records_separately(monkeypatch):
    p, generation, probe = gr.plan()
    assert p['rule'] == dict(probe='think_path', threshold=0.0) and set(p['probes']) == set(gr.PROBES) == set(gp.PROBES)
    assert set(p['generation']['files']) == set(gr.PINNED) and p['generation']['version'] == gr.GENERATION
    assert all('gate_run' not in n and 'gate_report' not in n and 'gate_probe' not in n for n in gr.PINNED)
    assert generation != probe and (generation, probe) == gr.plan()[1:]
    before = gr.keys_of(AIME, 'i', LARGE, 'p')
    monkeypatch.setitem(gp.PROBES['judge_path'], 'ask', 'Is it right?')
    after = gr.keys_of(AIME, 'i', LARGE, 'p')
    assert gr.plan()[1:] == (generation, probe)  # a reworded probe leaves both stores readable
    assert after['judge_path'] != before['judge_path']  # and gets records of its own
    assert all(after[k] == before[k] for k in before if k != 'judge_path')
    monkeypatch.setattr(gr, 'GENERATION', gr.GENERATION + 1)
    assert gr.plan()[1] != generation and gr.plan()[2] == probe


def test_one_solo_run_per_item_and_four_probes_and_one_continuation_per_prefix(bench):
    done = gr.work(bench.store[LARGE], bench.models, CFG, AIME, bench.cells, LARGE)
    assert done == dict(items=1, requests=3, generated=dict(alone=1, probe=12, continued=3), failures=[])
    assert [(s['model'], s['budget'], s['prefix']) for s in bench.solved] == [
        (LARGE, 'full', ''), (LARGE, 'full', t.SCREENED), (LARGE, 'full', 'An early online prefix'),
        (LARGE, 'full', 'Half of a line of')]
    assert len(bench.probes) == 12 and {p['model'] for p in bench.probes} == {LARGE}
    again = gr.work(bench.store[LARGE], bench.models, CFG, AIME, bench.cells, LARGE)
    assert again['generated'] == {} and len(bench.solved) == 4 and len(bench.probes) == 12  # records are kept
    small = gr.work(bench.store[SMALL], bench.models, CFG, AIME, bench.cells, SMALL)
    assert small == dict(items=1, requests=1, generated=dict(alone=1, probe=4, continued=1), failures=[])
    assert [(s['model'], s['prefix']) for s in bench.solved[4:]] == [(SMALL, ''), (SMALL, 'The larger model began with')]
    status = study.read_json(bench.root/SMALL/'status.json')
    assert status['state'] == 'running' and status['task'].startswith('continued ') and status['receiver'] == SMALL
    with pytest.raises(RuntimeError, match='unknown item'):
        gr.work(bench.store[LARGE], bench.models, CFG, AIME, bench.cells, LARGE, ['aime2025/test/99'])


def test_the_requests_are_the_question_alone_and_the_plain_continuation(bench):
    pinned = gr.ctl.think_prompt
    gr.work(bench.store[LARGE], bench.models, CFG, AIME, bench.cells, LARGE)
    assert gr.ctl.think_prompt is pinned  # the direct seam puts the pinned prompt back
    alone, cut, plain, half = (s['res']['stages'][0] for s in bench.solved[:4])
    assert alone['prompt'].endswith('<think>\n') and alone['prompt'].count('<think>\n') == 1
    assert t.ITEM['question'] in alone['prompt'] and t.SCREENED not in alone['prompt']
    ref = bench.cells[0]['screened_ref']
    # a cut reasoning: the earlier 정답 노출 전 request without its line break, and no cue
    assert ref['prompt'].endswith(t.SCREENED + '\n') and cut['prompt'] == ref['prompt'][:-1]
    assert cut['seed'] == ref['seed']
    assert plain['prompt'] == alone['prompt'] + 'An early online prefix\n'  # a whole reasoning keeps the line break
    assert half['prompt'] == alone['prompt'] + 'Half of a line of'           # half of one is continued at the cut
    assert all(s['res']['stages'][0]['seed'] == alone['seed'] for s in bench.solved)
    for text in (c for spec in gp.PROBES.values() for c in spec.get('cue', {}).values()):
        assert all(text not in s['res']['stages'][0]['prompt'] for s in bench.solved)  # no review text is generated on
    keys = gr.keys_of(AIME, t.ITEM['id'], LARGE, rs.sha_text(t.SCREENED))
    row = bench.store[LARGE].read('continued', keys['continued'])
    res = bench.solved[1]['res']
    assert row['sent'] and row['receiver'] == LARGE and row['provider'] == SMALL and row['seed'] == 17
    assert row['cells'] == ['online:16384', 'offline:100'] and row['screening'] == 'cut' and row['prefix_tokens'] == 7
    assert row['seconds'] == res['seconds'] and row['predicted'] == res['evaluation'].get('answer')
    assert row['output_tokens'] == res['stages'][0]['generation']['output_tokens']
    assert row['input_tokens'] == res['stages'][0]['generation']['input_tokens']
    assert row['text'] == res['additional_trace']['text'] and row['prompt_sha'] == rs.sha_text(ref['prompt'][:-1])
    assert row['seam'] == 'direct'
    whole = bench.store[LARGE].read('continued', gr.keys_of(AIME, t.ITEM['id'], LARGE,
                                                            rs.sha_text('An early online prefix'))['continued'])
    assert whole['seam'] == 'newline' and whole['prompt_sha'] == rs.sha_text(plain['prompt'])
    assert row['correct'] == bool(res['status'] == 'completed' and res['evaluation'].get('correct'))
    assert row['written_by'] == study.sha(HERE/'gate_run.py') and row['protocol'] == 'generation-fp'
    solo = bench.store[LARGE].read('alone', gr.keys_of(AIME, t.ITEM['id'], LARGE)['alone'])
    assert solo['sent'] and solo['prompt_sha'] == rs.sha_text(alone['prompt']) and 'provider' not in solo
    assert solo['seam'] is None
    asked = bench.store[LARGE].read('probe', keys['think_path'])
    assert asked['doubt'] == pytest.approx(math.log(0.3/0.6)) and asked['dataset'] == AIME
    assert asked['protocol'] == 'probe-fp'


def test_tasks_choose_what_is_generated(bench):
    only_probes = gr.work(bench.store[LARGE], bench.models, CFG, AIME, bench.cells, LARGE, tasks=('probe',))
    assert only_probes['generated'] == dict(probe=12) and bench.solved == []
    rest = gr.work(bench.store[LARGE], bench.models, CFG, AIME, bench.cells, LARGE, tasks=('alone', 'continued'))
    assert rest['generated'] == dict(alone=1, continued=3) and len(bench.probes) == 12
    with pytest.raises(RuntimeError, match='unknown task'):
        gr.work(bench.store[LARGE], bench.models, CFG, AIME, bench.cells, LARGE, tasks=('judge',))


def test_a_cut_cell_has_to_repeat_its_earlier_request(bench):
    bench.cells[0]['screened_ref']['prompt'] += ' '
    with pytest.raises(RuntimeError, match='differs from the earlier'):
        gr.generate(bench.models, CFG, t.ITEM, LARGE, t.SCREENED, bench.cells[0]['screened_ref'])
    done = gr.work(bench.store[LARGE], bench.models, CFG, AIME, bench.cells, LARGE)
    assert done['generated'] == dict(alone=1, probe=12, continued=2)  # the other requests of the item still run
    (failure,) = done['failures']
    assert failure['item'] == t.ITEM['id'] and failure['task'] == 'continued online:16384+offline:100'
    assert 'differs from the earlier' in failure['error']
    keys = gr.keys_of(AIME, t.ITEM['id'], LARGE, rs.sha_text(t.SCREENED))
    assert bench.store[LARGE].read('continued', keys['continued']) is None  # nothing is saved for a failed check


def test_failures_in_a_row_stop_the_run(bench, monkeypatch):
    def broken(*a, **k):
        raise RuntimeError('CUDA out of memory')
    monkeypatch.setattr(gr, 'generate', broken)
    monkeypatch.setattr(gp, 'ask', broken)
    with pytest.raises(RuntimeError, match='several requests failed in a row'):
        gr.work(bench.store[LARGE], bench.models, CFG, AIME, bench.cells, LARGE)
    status = study.read_json(bench.root/LARGE/'status.json')
    assert len(status['failures']) == gr.MAX_FAILURES_IN_A_ROW - 1 and status['generated'] == {}


def test_prefixes_are_collected_item_by_item(bench):
    twin = dict(tg.keep(SMALL, 'offline', 25, 'Okay, let me think.'), item=dict(t.ITEM, id='aime2025/test/3'))
    cells = bench.cells + [tg.keep(SMALL, 'offline', 25, 'Okay, let me think.'), twin]
    grouped = gr.by_item(cells, LARGE)  # two items hand over the same short text
    assert list(grouped) == [t.ITEM['id'], 'aime2025/test/3'] and len(grouped['aime2025/test/3'][1]) == 1
    assert [r['cells'] for r in grouped[t.ITEM['id']][1]][-1] == ['offline:25']
    assert len(gr.by_item(cells)[t.ITEM['id']][1]) == 5 and gr.by_item(cells, SMALL)['aime2025/test/3'][1] == []


def test_a_prefix_that_leaves_no_room_is_recorded_as_not_sent(bench, monkeypatch):
    monkeypatch.setattr(study, 'solve', lambda *a, **k: dict(status='unavailable', cause='too long', stages=[],
                                                              evaluation={}, flags=[], seconds=0.1,
                                                              additional_trace=None, observations=[]))
    row = gr.generate(bench.models, CFG, t.ITEM, LARGE, 'x')
    assert not row['sent'] and not row['correct'] and row['output_tokens'] == 0 and row['cause'] == 'too long'
    assert row['termination'] == 'not_sent' and row['text'] == ''


def test_keys_differ_by_dataset_item_receiver_prefix_and_kind():
    a = gr.keys_of(AIME, 'i', LARGE, 'p')
    assert set(a) == set(gr.PROBES) | {'continued'} and len(set(a.values())) == 5
    assert a['think_path'][:3] == ('probe', 'think_path', gr.probe_digest('think_path'))
    assert gr.keys_of(AIME, 'i', LARGE) == dict(alone=('alone', AIME, 'i', LARGE, 17))
    others = [gr.keys_of('mmlupro', 'i', LARGE, 'p'), gr.keys_of(AIME, 'j', LARGE, 'p'),
              gr.keys_of(AIME, 'i', SMALL, 'p'), gr.keys_of(AIME, 'i', LARGE, 'q')]
    assert all(a[k] != o[k] for o in others for k in a)


def everything(bench):
    for m in study.MODEL_KEYS:
        gr.work(bench.store[m], bench.models, CFG, AIME, bench.cells, m)


def test_lines_hold_both_branches_of_this_run(bench):
    made, left = rep.lines(bench.store, AIME, bench.cells, 'think_path')
    assert made == [] and left == dict(no_prefix=1, not_generated_yet=5)
    everything(bench)
    made, left = rep.lines(bench.store, AIME, bench.cells, 'think_path')
    assert left == dict(no_prefix=1) and len(made) == 5
    assert [(l['direction'], l['cell']) for l in made] == [
        (SMALL+'->'+LARGE, 'online:16384'), (SMALL+'->'+LARGE, 'offline:100'), (SMALL+'->'+LARGE, 'online:8192'),
        (SMALL+'->'+LARGE, 'offline:50'), (LARGE+'->'+SMALL, 'offline:25')]
    alone, cut = (next(s['res'] for s in bench.solved if s['model'] == LARGE and s['prefix'] == text)
                  for text in ('', t.SCREENED))
    first = made[0]
    assert first['prefix'] == rs.sha_text(t.SCREENED) == made[1]['prefix'] and first['doubt'] == pytest.approx(math.log(0.5))
    assert first['donor_seconds'] == 6.0 and first['probe_seconds'] == 2.5  # the 정답 노출 전 cut, not the original one
    assert made[2]['donor_seconds'] == 30.0
    assert first['keep'] == dict(correct=False, seconds=cut['seconds'],
                                 tokens=cut['stages'][0]['generation']['output_tokens'])
    assert first['discard'] == dict(correct=False, seconds=alone['seconds'],
                                    tokens=alone['stages'][0]['generation']['output_tokens'])


def line(direction, doubt, keep, alone, item='a'):
    return dict(direction=direction, item=item, cell='offline:50', prefix=str(doubt), doubt=doubt, probe_seconds=3.0,
                donor_seconds=100.0, keep=dict(correct=keep, seconds=40.0, tokens=400),
                discard=dict(correct=alone, seconds=90.0, tokens=900))


def test_tally_follows_the_threshold_and_counts_what_the_cell_pays():
    made = [line('a->b', -2.0, True, False), line('a->b', 1.0, False, True), line('a->b', 0.5, True, True),
            line('a->b', None, False, True), line('b->a', -1.0, True, True)]
    out = rep.tally(made, 0.0, cells=[dict(provider='a')])
    ab = out['a->b']
    assert (ab['judged'], ab['KEEP'], ab['DISCARD']) == (4, 2, 2)  # no doubt (probe not sent) keeps
    assert (ab['gate'], ab['plain_continuation'], ab['receiver_alone'], ab['better_branch']) == (3, 2, 3, 4)
    assert (ab['only_keep_is_right'], ab['only_keep_is_right_and_taken']) == (1, 1)
    assert (ab['only_discard_is_right'], ab['only_discard_is_right_and_taken']) == (2, 1)
    assert ab['mean_seconds_to_answer'] == dict(gate=(2*(100+3+40) + 2*(100+3+90))/4, plain_continuation=140.0,
                                                receiver_alone=90.0)
    assert ab['mean_receiver_tokens'] == dict(gate=(2*400 + 2*900)/4, plain_continuation=400.0, receiver_alone=900.0)
    assert out['b->a']['gate'] == 1 and out['b->a']['KEEP'] == 1
    low = rep.tally(made, -5.0)['a->b']
    assert (low['KEEP'], low['DISCARD'], low['gate']) == (1, 3, 2)  # the line without a doubt still keeps


def test_sweep_reads_the_lines_that_have_a_doubt():
    made = [line('a->b', -2.0, True, False, 'x'), line('a->b', 1.0, False, True, 'y'), line('a->b', None, False, True)]
    out = rep.sweep(made)['a->b']
    assert out['cells'] == 2 and out['threshold_0'] == (2, 1300) and out['keep_all'] == (1, 800)


def test_saved_compares_the_new_records_with_the_saved_rows(bench):
    everything(bench)
    def generation(prefix):
        return next(s['res'] for s in bench.solved if s['model'] == LARGE and s['prefix'] == prefix)['stages'][0]['generation']
    cut_tokens = bench.cells[0]['screened_ref']['previous_receiver_output']
    plain, alone = generation('An early online prefix'), generation('')
    whole = alone['input_tokens'] + alone['output_tokens']
    old = {(c['item']['id'], c['provider'], c['method'], int(c['level'])):
           tg.solo(1000.0, 99999, False, alone_tokens=whole) for c in bench.cells}
    old[(t.ITEM['id'], SMALL, 'online', 8192)] = tg.solo(130.0, 20 + plain['output_tokens'], False, alone_tokens=whole)
    out = rep.saved(bench.store, AIME, bench.cells, old)
    ab = out[SMALL+'->'+LARGE]
    # per unique prefix, by its seam (the screened one and half a line are cut partway), and per item
    assert ab['continued_direct'] == 2 and ab['continued_newline'] == 1 and ab['alone'] == 1
    assert ab['alone_same_token_count'] == 1 and ab['alone_same_answer_correctness'] == 1
    mock_cut = generation(t.SCREENED)['output_tokens']
    assert ab['continued_newline_same_token_count'] == 1  # a whole reasoning asks what the saved row asked
    assert ab['continued_direct_same_token_count'] == (mock_cut == cut_tokens)
    # the cut cell was right in the saved run
    assert ab['continued_direct_right_saved'] == 1 and ab['continued_direct_right_now'] == 0
    assert out[LARGE+'->'+SMALL]['continued_direct'] == 1


def test_progress_and_look_read_the_records(bench):
    assert rep.progress(bench.store, AIME, bench.cells)[LARGE] == dict(items=1, prefixes=3, alone=0, continued=0, probed=0)
    gr.work(bench.store[LARGE], bench.models, CFG, AIME, bench.cells, LARGE)
    got = rep.progress(bench.store, AIME, bench.cells)
    assert got[LARGE] == dict(items=1, prefixes=3, alone=1, continued=3, probed=3)
    assert got[SMALL] == dict(items=1, prefixes=1, alone=0, continued=0, probed=0)
    seen = rep.look(bench.store, AIME, bench.cells, LARGE, t.ITEM['id'])
    assert seen['alone']['gold'] == '81' and len(seen['prefixes']) == 3
    first = seen['prefixes'][0]
    assert first['cells'] == ['online:16384', 'offline:100'] and first['screening'] == 'cut'
    assert first['prefix_ends'] == t.SCREENED and set(first['doubt']) == set(gr.PROBES)
    assert first['doubt']['think_path'] == round(math.log(0.5), 2) and first['continued']['sent']


def test_mmlupro_cells_are_every_saved_cut_of_every_item(models, monkeypatch):
    item = dict(id='mmlupro/validation/5', dataset='mmlupro', kind='choice', question='Pick one. A. x B. y', answer='B')
    second = dict(item, id='mmlupro/validation/6')
    data = {'aime2025': [t.ITEM], 'mmlupro': [item, second]}
    monkeypatch.setattr(study, 'Study', lambda *a: 'saved')
    monkeypatch.setattr(rc, 'original_index', lambda saved, phase: dict(saved=saved, phase=phase))

    def point(saved, it, provider, method, level, index):
        assert (saved, index['phase']) == ('saved', rc.FIXED)
        empty = provider == LARGE and method == 'online' and level == 256
        made = dict(error='no usable prefix') if empty else dict(text='%s %s %s %s' % (it['id'], provider, method, level),
                                                                  n=9, cost=dict(seconds=2.0))
        return made, 'full', 'src', 'natural'
    monkeypatch.setattr(rc, 'saved_point', point)
    cells = gr.mmlu_cells(data, CFG, 'sig')
    assert len(cells) == 28 and {c['item']['id'] for c in cells} == {item['id'], second['id']}
    assert [c['action'] for c in cells].count('no_delivery') == 2 and cells[7]['action'] == 'no_delivery'
    assert all('previous_screened_correct' not in c for c in cells)  # no saved receiver row is read
    reqs = gb.requests(cells)
    assert len(reqs) == 26 and sum(r['key'][0] == LARGE for r in reqs) == 14
    monkeypatch.setattr(gr.base, 'setup', lambda: (data, CFG, None, 'sig'))
    assert gr.cells_of('mmlupro')[0] is CFG and len(gr.cells_of('mmlupro')[1]) == 28
    with pytest.raises(RuntimeError, match='unknown dataset'):
        gr.cells_of('gsm8k')


def test_run_holds_its_own_lock_and_shares_the_gpu_lock(bench, tmp_path, monkeypatch):
    monkeypatch.setattr(gr, 'cells_of', lambda dataset: ({AIME: t.CFG, 'mmlupro': t.CFG}, bench.cells))
    monkeypatch.setattr(gr.base, 'BASE', tmp_path)
    monkeypatch.setattr(MockBackend, 'close', lambda self: None, raising=False)
    loaded, held = [], []

    def load(configs, keys):
        loaded.append(keys)
        with (tmp_path/'.controlled-pilot.lock').open('a') as other:
            fcntl.flock(other, fcntl.LOCK_SH | fcntl.LOCK_NB)  # the other receiver can run beside this one
            fcntl.flock(other, fcntl.LOCK_UN)
            try:
                fcntl.flock(other, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                held.append('exclusive job waits')
        with (tmp_path/'new'/LARGE/'worker.lock').open('a') as same:
            try:
                fcntl.flock(same, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                held.append('same receiver is refused')
        return {k: bench.models[k] for k in keys}, {k: 1.5 for k in keys}
    monkeypatch.setattr(gr, 'load', load)
    gr.run(LARGE, (AIME,), None, tmp_path/'new')
    assert loaded == [[LARGE]] and held == ['exclusive job waits', 'same receiver is refused']
    manifest = study.read_json(tmp_path/'new'/'protocol.json')
    plan, generation, probe = gr.plan()
    assert manifest == dict(plan=plan, generation=generation, probe=probe) and manifest['plan']['rule'] == gr.RULE
    status = study.read_json(tmp_path/'new'/LARGE/'status.json')
    assert status['state'] == 'completed' and status['done'][AIME]['generated'] == dict(alone=1, probe=12, continued=3)
    files = rep.stores(tmp_path/'new')
    assert rep.progress(files, AIME, bench.cells)[LARGE]['continued'] == 3
    gr.run(LARGE, (AIME,), [9], tmp_path/'new')  # the records are served again
    assert study.read_json(tmp_path/'new'/LARGE/'status.json')['state'] == 'part_done' and len(bench.solved) == 4
    gr.run(LARGE, (AIME,), None, tmp_path/'new', ('probe',))
    assert study.read_json(tmp_path/'new'/LARGE/'status.json')['tasks'] == ['probe'] and len(bench.probes) == 12
    monkeypatch.setitem(gp.PROBES['judge_path'], 'ask', 'Is it right?')
    gr.run(LARGE, (AIME,), None, tmp_path/'new')  # a reworded probe is asked again; nothing else is generated
    assert len(bench.probes) == 15 and len(bench.solved) == 4
    monkeypatch.setattr(gr, 'GENERATION', gr.GENERATION + 1)
    with pytest.raises(RuntimeError, match='use a new folder'):
        gr.run(LARGE, (AIME,), None, tmp_path/'new')
    with pytest.raises(RuntimeError, match='unknown receiver or dataset'):
        gr.run('qwen3_14b', (AIME,), None, tmp_path/'new')


def test_a_whole_reasoning_keeps_the_line_break_and_a_cut_one_is_continued_at_the_cut(bench):
    def cell(action, stop, method, level):
        return dict(action=action, stop=stop, method=method, level=level)
    assert gr.whole(cell('keep', 'natural', 'offline', 100)) and gr.whole(cell('keep', 'natural', 'online', 16384))
    assert not gr.whole(cell('keep', 'natural', 'offline', 75))        # part of a finished reasoning
    assert not gr.whole(cell('keep', 'planned_budget', 'online', 512))  # stopped by the cap
    assert not gr.whole(cell('cut', 'natural', 'offline', 100))         # 정답 노출 전: cut before the answer appears
    item, reqs = gr.by_item(bench.cells, LARGE)[t.ITEM['id']]
    assert [(r['cells'], r['seam']) for r in reqs] == [
        (['online:16384', 'offline:100'], 'direct'), (['online:8192'], 'newline'), (['offline:50'], 'direct')]
    mixed = [dict(c) for c in bench.cells if c['action'] == 'keep' and c['provider'] == SMALL]
    mixed[1] = dict(mixed[1], point=mixed[0]['point'])  # the offline:50 cell now hands over the online cell's text
    with pytest.raises(RuntimeError, match='whole reasoning in one cell'):
        gr.by_item(mixed, LARGE)
    with pytest.raises(RuntimeError, match='unknown seam'):
        gr.generate(bench.models, CFG, item, LARGE, '', None, 'direct')


def test_a_prefix_that_two_cells_share_repeats_the_saved_rows_when_it_matches_one_of_them(bench):
    cells = [tg.keep(SMALL, 'online', 16384, 'A whole reasoning.'), tg.keep(SMALL, 'offline', 100, 'A whole reasoning.')]
    gr.work(bench.store[LARGE], bench.models, CFG, AIME, cells, LARGE)
    made = next(s['res'] for s in bench.solved if s['prefix'] == 'A whole reasoning.')['stages'][0]['generation']
    alone = next(s['res'] for s in bench.solved if s['prefix'] == '')['stages'][0]['generation']
    whole = alone['input_tokens'] + alone['output_tokens']
    old = {(t.ITEM['id'], SMALL, 'online', 16384): tg.solo(130.0, 20 + made['output_tokens'] + 1, False, alone_tokens=whole),
           (t.ITEM['id'], SMALL, 'offline', 100): tg.solo(130.0, 20 + made['output_tokens'], False, alone_tokens=whole)}
    ab = rep.saved(bench.store, AIME, cells, old)[SMALL+'->'+LARGE]
    assert ab['continued_newline'] == 1 and ab['continued_newline_same_token_count'] == 1
    assert ab['alone'] == 1 and ab['alone_same_token_count'] == 1
    old[(t.ITEM['id'], SMALL, 'offline', 100)] = old[(t.ITEM['id'], SMALL, 'online', 16384)]
    assert rep.saved(bench.store, AIME, cells, old)[SMALL+'->'+LARGE]['continued_newline_same_token_count'] == 0
