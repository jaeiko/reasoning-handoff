"""CPU-only checks for gate_probe.py against the pinned 8fbd2d07 library (mock models, no GPU).

    URP_FOLLOWUP_LIBRARY=<8fbd2d07 checkout>/src python -m pytest -q -p no:cacheprovider review-1213/test_gate_probe.py

The mock tokenizer is one byte per token, so ' Yes' and ' No' would start with the same token; the tests that
reach the model give each reply its own first byte and stand in for the forward pass.
"""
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
import review_continue as rc
import review_screened as rs
import study
import test_gate_branch as tg
import test_review_screened as t

from handoff.backend import MockBackend

SMALL, LARGE = study.MODEL_KEYS
CFG = tg.CFG
Y, y, N, n = (ord(c) for c in 'YyNn')


@pytest.fixture
def models():
    return {k: MockBackend(study.MODELS[k]) for k in study.MODEL_KEYS}


@pytest.fixture
def replies(monkeypatch):
    """Two written forms per reply with distinct first bytes, and a forward pass that returns fixed values."""
    for spec in gp.PROBES.values():
        monkeypatch.setitem(spec, 'positive', ('Yes', 'yes'))
        monkeypatch.setitem(spec, 'negative', ('No', 'no'))
    seen = []

    def forward(model, prompt, chunk, ids):
        seen.append(dict(model=model.spec.key, prompt=prompt, chunk=chunk, ids=ids))
        values = {Y: math.log(0.5), y: math.log(0.1), N: math.log(0.25), n: math.log(0.05)}
        return dict(logp={i: values[i] for i in ids}, top=Y, top_logp=math.log(0.5),
                    input_tokens=len(prompt.encode('utf-8')), seconds=2.5)
    monkeypatch.setattr(gp, 'next_token', forward)
    return seen


def test_probes_ask_one_question_with_two_replies():
    for name, spec in gp.PROBES.items():
        assert set(spec) >= {'positive', 'negative'} and ('cue' in spec) != ('shown' in spec)
        assert len(spec['positive']) == len(spec['negative']) == 2
        texts = list(spec['cue'].values()) if 'cue' in spec else [spec['ask']]
        for text in texts:
            assert 'An unfinished thought, or a doubt that the reasoning raises itself, does not make it wrong' in text
            assert 'smaller model' not in text and 'larger model' not in text
    think = gp.PROBES['think_path']['cue']
    assert all(c.startswith('\n\nBefore continuing,') and c.endswith('Answer (Yes or No):') for c in think.values())
    assert 'it may contain a mistake' in think[SMALL] and 'most likely right' in think[LARGE]
    assert gp.PROBES['judge_path']['shown'] is gb.SHOWN and gp.PROBES['judge_keep']['shown'] is gb.SHOWN
    neutral = gp.PROBES['judge_path_neutral']['shown']
    assert neutral[SMALL] == neutral[LARGE] and 'Qwen3' not in neutral[SMALL] and 'mistake' not in neutral[SMALL]
    assert gp.PROBES['judge_path']['ask'].endswith('Reply with one word: Yes or No.')
    assert gp.PROBES['judge_keep']['ask'].endswith('Reply with one letter: A or B.')
    assert '(A) keep this reasoning' in gp.PROBES['judge_keep']['ask']
    assert gp.PROBES['judge_keep']['positive'] == ('A', ' A') and gp.PROBES['judge_keep']['negative'] == ('B', ' B')


def test_think_probe_is_the_plain_request_plus_the_question(tmp_path, models):
    req = gb.requests(tg.cells(tmp_path, models))[0]
    prompt = gp.prompt_of(models[LARGE], req['cell'], req['text'], 'think_path')
    cue = gp.PROBES['think_path']['cue'][SMALL]
    assert prompt == req['cell']['screened_ref']['prompt'][:-1] + cue  # no line break: the reply follows the colon
    assert prompt.endswith('Answer (Yes or No):') and prompt.count('<think>\n') == 1


@pytest.mark.parametrize('probe', ['judge_path', 'judge_path_neutral', 'judge_keep'])
def test_judge_probes_show_the_reasoning_in_the_question_turn(tmp_path, models, probe):
    for req in (gb.requests(tg.cells(tmp_path, models))[0], gb.requests(tg.cells(tmp_path, models))[3]):
        provider = req['cell']['provider']
        prompt = gp.prompt_of(models[study.other(provider)], req['cell'], req['text'], probe)
        assert prompt.endswith(gp.CLOSED) and prompt.count('<think>') == 1  # thinking is closed; the reply is next
        head = prompt[:-len(gp.CLOSED)]
        assert '--- reasoning so far ---\n' + req['text'] + '\n--- end of the reasoning so far ---' in head
        assert head.index(t.ITEM['question']) < head.index('--- reasoning so far') < head.index('Do not solve')
        assert '<answer>' not in head and 'Return a single integer' not in head  # no answer is asked for here
        named = probe != 'judge_path_neutral'
        assert ('smaller model (Qwen3-4B)' in head) == (named and provider == SMALL)
        assert ('larger model (Qwen3-8B)' in head) == (named and provider == LARGE)


def test_option_ids_take_the_first_token_of_every_form(models):
    tok = models[SMALL].tokenizer
    assert gp.option_ids(tok, ('Yes', 'yes', 'Yes')) == sorted([Y, y])
    assert gp.option_ids(tok, ('Yes', ' Yes')) == sorted([Y, ord(' ')])


def test_ask_reads_the_doubt_from_the_two_replies(tmp_path, models, replies):
    req = gb.requests(tg.cells(tmp_path, models))[0]
    row = gp.ask(models, CFG, req, 'judge_path')
    sent = replies[0]
    assert sent['model'] == LARGE and sent['ids'] == sorted([Y, y]) + sorted([N, n])
    assert sent['chunk'] == CFG['aime2025']['prefill_chunk_size']
    assert sent['prompt'] == gp.prompt_of(models[LARGE], req['cell'], req['text'], 'judge_path')
    assert row['logp_positive'] == pytest.approx(math.log(0.6)) and row['logp_negative'] == pytest.approx(math.log(0.3))
    assert row['doubt'] == pytest.approx(math.log(0.3/0.6)) and row['mass'] == pytest.approx(0.9)
    assert row['gate'] == 'judge_path' and row['receiver'] == LARGE and row['provider'] == SMALL
    assert row['cells'] == ['online:16384', 'offline:100'] and row['prefix_sha'] == rs.sha_text(t.SCREENED)
    assert row['prompt_sha'] == rs.sha_text(sent['prompt']) and row['input_tokens'] == len(sent['prompt'].encode())
    assert row['status'] == 'completed' and row['seconds'] == 2.5 and row['trace_tokens'] == 0
    assert row['top'] == 'Y' and row['reply_tokens'] == dict(positive=['Y', 'y'], negative=['N', 'n'])


def test_ask_refuses_replies_that_share_a_first_token(tmp_path, models):
    req = gb.requests(tg.cells(tmp_path, models))[0]
    with pytest.raises(RuntimeError, match='same token'):
        gp.ask(models, CFG, req, 'judge_path')  # ' Yes' and ' No' both start with a space in the mock tokenizer


def test_ask_records_a_probe_that_does_not_fit(tmp_path, models, replies, monkeypatch):
    req = gb.requests(tg.cells(tmp_path, models))[0]
    monkeypatch.setattr(gp.ctl, 'context_limit', lambda model: 50)
    row = gp.ask(models, CFG, req, 'think_path')
    assert row['status'] == 'not_sent' and row['doubt'] is None and row['seconds'] == 0.0 and replies == []
    assert gp.decided([row])[0]['decision'] is None


def test_decided_applies_the_threshold():
    rows = [dict(doubt=-2.0), dict(doubt=0.0), dict(doubt=0.4), dict(doubt=None)]
    assert [r['decision'] for r in gp.decided(rows)] == ['KEEP', 'KEEP', 'DISCARD', None]
    assert [r['decision'] for r in gp.decided(rows, -3.0)] == ['DISCARD', 'DISCARD', 'DISCARD', None]
    assert [r['decision'] for r in gp.decided(rows, 1.0)] == ['KEEP', 'KEEP', 'KEEP', None]


def made_cells():
    item = lambda k: dict(t.ITEM, id='aime2025/test/%d' % k)
    cells = [tg.keep(SMALL, 'offline', 50, 'wrong setup', item=item(17)),            # only the receiver alone is right
             tg.keep(SMALL, 'offline', 75, 'wrong setup', item=item(17)),            # the same prefix again
             tg.keep(SMALL, 'offline', 25, 'right start', item=item(9), old=True),   # only the continuation is right
             tg.keep(SMALL, 'online', 8192, 'easy item', item=item(2), old=True),    # both right
             tg.keep(SMALL, 'online', 16384, 'hard item', item=item(6)),             # both wrong
             t.plain_cell('no_delivery', SMALL, 'offline', 100),
             tg.keep(LARGE, 'offline', 50, 'larger one', item=item(2), old=True)]
    baseline = {('aime2025/test/17', SMALL, 'offline', 50): tg.solo(130.0, 520, True),
                ('aime2025/test/17', SMALL, 'offline', 75): tg.solo(130.0, 520, True),
                ('aime2025/test/9', SMALL, 'offline', 25): tg.solo(130.0, 520, False),
                ('aime2025/test/2', SMALL, 'online', 8192): tg.solo(130.0, 520, True),
                ('aime2025/test/6', SMALL, 'online', 16384): tg.solo(130.0, 520, False),
                ('aime2025/test/2', LARGE, 'offline', 50): tg.solo(80.0, 120, False, 50.0, 700)}

    def row(receiver, text, doubt):
        return dict(receiver=receiver, prefix_sha=rs.sha_text(text), doubt=doubt, seconds=3.0, trace_tokens=0)
    rows = [row(LARGE, 'wrong setup', 1.5), row(LARGE, 'right start', -2.0), row(LARGE, 'easy item', -0.5),
            row(LARGE, 'hard item', 0.5), row(SMALL, 'larger one', -4.0)]
    return cells, baseline, rows


def test_score_follows_the_threshold():
    cells, baseline, rows = made_cells()
    a = gp.score(cells, baseline, rows)[SMALL+'->'+LARGE]
    assert (a['cells'], a['judged'], a['decided_DISCARD'], a['decided_KEEP']) == (6, 5, 3, 2)
    assert (a['gate'], a['plain_continuation'], a['receiver_alone'], a['better_branch']) == (4, 2, 3, 4)
    # provider 30 s to the cut + 3 s probe + the branch: three cells alone (300 s), two continued (100 s)
    assert a['mean_seconds_to_answer']['gate'] == pytest.approx((3*333.0 + 2*133.0)/5)
    assert a['mean_receiver_tokens']['gate'] == pytest.approx((3*9000 + 2*500)/5)
    keep_all = gp.score(cells, baseline, rows, 9.0)[SMALL+'->'+LARGE]
    assert keep_all['gate'] == keep_all['plain_continuation'] == 2 and keep_all['decided_KEEP'] == 5
    b = gp.score(cells, baseline, rows)[LARGE+'->'+SMALL]
    assert (b['judged'], b['decided_KEEP'], b['gate']) == (1, 1, 1)


def test_table_and_sweep():
    cells, baseline, rows = made_cells()
    lines = gp.table(cells, baseline, rows)
    assert len(lines) == 6 and {line['direction'] for line in lines} == {SMALL+'->'+LARGE, LARGE+'->'+SMALL}
    first = lines[0]
    assert (first['item'], first['cell'], first['doubt']) == ('aime2025/test/17', 'offline:50', 1.5)
    assert first['keep'] == dict(correct=False, seconds=100.0, tokens=500) and first['discard']['correct'] is True
    mine = [line for line in lines if line['direction'] == SMALL+'->'+LARGE]
    assert gp.thresholds(mine) == [-3.0, -1.25, 0.0, 1.0, 2.5]
    assert gp.at(mine, 0.0) == (4, 3*9000 + 2*500) and gp.at(mine, 1.0) == (4, 2*9000 + 3*500)
    assert gp.at(mine, math.inf) == (2, 5*500) and gp.at(mine, -math.inf) == (3, 5*9000)
    assert gp.best(mine) == (1.0, 4, 2*9000 + 3*500)  # as many right answers as at 0 with fewer receiver tokens
    assert gp.thresholds([]) == [] and gp.best([]) is None
    out = gp.sweep(lines)[SMALL+'->'+LARGE]
    assert (out['cells'], out['prefixes'], out['doubt_above_0']) == (5, 4, 2)
    assert out['keep_all'] == (2, 2500) and out['discard_all'] == (3, 45000) and out['threshold_0'] == (4, 28000)
    assert out['best_threshold'] == dict(threshold=1.0, right=4, tokens=19500)
    assert (out['prefixes_continuation_wrong'], out['prefixes_discard_helps']) == (2, 1)
    assert out['auroc_continuation_wrong'] == 1.0 and out['auroc_discard_helps'] == 1.0
    # each item is decided by the threshold chosen on the other items: 17 -> keep (wrong), 9 keep, 2 keep, 6 keep
    assert out['leave_one_item_out'] == [2, 5*500]
    other = gp.sweep(lines)[LARGE+'->'+SMALL]
    assert other['auroc_continuation_wrong'] is None and other['keep_all'] == (1, 100)


def test_auroc_counts_ties_as_a_half():
    assert gp.auroc([(1.0, True), (0.0, False)]) == 1.0 and gp.auroc([(0.0, True), (1.0, False)]) == 0.0
    assert gp.auroc([(1.0, True), (1.0, False), (0.0, False)]) == 0.75
    assert gp.auroc([(1.0, True)]) is None and gp.auroc([]) is None


def test_run_saves_each_row_and_resumes(tmp_path, models, replies, monkeypatch):
    made = tg.cells(tmp_path, models)
    monkeypatch.setattr(gp, 'STORE', tmp_path/'probe')
    monkeypatch.setattr(rs, 'prepare', lambda: (None, CFG, None, None, None, made))
    monkeypatch.setattr(rc, 'load_models', lambda cfg: (models, {SMALL: 1.0, LARGE: 1.0}))
    monkeypatch.setattr(gp.base, 'BASE', tmp_path)
    monkeypatch.setattr(MockBackend, 'close', lambda self: None, raising=False)
    gp.run(['think_path', 'judge_keep'])
    assert len(replies) == 8  # four unique prefixes for each probe
    saved = study.read_json(gp.result_file('judge_keep'))
    assert len(saved['rows']) == 4 and saved['ask'] == gp.PROBES['judge_keep']['ask'] and saved['cue'] is None
    assert saved['positive'] == ['Yes', 'yes'] and all(r['doubt'] is not None for r in saved['rows'])
    assert study.read_json(gp.result_file('think_path'))['cue'] == gp.PROBES['think_path']['cue']
    assert study.read_json(tmp_path/'probe'/'status.json')['state'] == 'completed'
    gp.run(['think_path', 'judge_keep'])
    assert len(replies) == 8  # saved rows are not asked again
    gp.run(['judge_path'], [t.ITEM['id']])
    assert len(replies) == 12 and len(gp.read_rows('judge_path')) == 4
    with pytest.raises(RuntimeError, match='no request is left'):
        gp.run(['think_path'], ['aime2025/test/99'])
    with pytest.raises(RuntimeError, match='unknown probe'):
        gp.run(['nope'])


def test_mmlupro_cells_are_what_the_plain_run_delivered(models, monkeypatch):
    item = dict(id='mmlupro/test/5', dataset='mmlupro', kind='choice', question='Pick one. A. x B. y', answer='B')
    not_run = dict(item, id='mmlupro/test/6')  # fixed_receiver_on has no row for this one
    monkeypatch.setattr(gp.base, 'setup', lambda: ({'aime2025': [t.ITEM], 'mmlupro': [item, not_run]}, CFG, None, 'sig'))
    monkeypatch.setattr(study, 'Study', lambda *a: 'saved')
    monkeypatch.setattr(rc, 'original_index', lambda saved, phase: dict(saved=saved, phase=phase))
    seen = []

    def point(saved, it, provider, method, level, index):
        seen.append((saved, index['phase'], it['id'], provider, method, level))
        empty = provider == LARGE and method == 'online' and level == 256
        made = dict(error='no usable prefix') if empty else dict(text='%s %s %s' % (provider, method, level), n=9,
                                                                  cost=dict(seconds=2.0))
        return made, None, 'src-%s-%s' % (method, level), None
    monkeypatch.setattr(rc, 'saved_point', point)
    rows = {('mmlupro/test/5', who, method, level): dict(source_ref='src-%s-%s' % (method, level),
                                                         correct=str(who == SMALL and level == 50))
            for who in (SMALL, LARGE) for method, levels in (('online', (256, 512, 1024)), ('offline', (25, 50, 75, 100)))
            for level in levels}
    monkeypatch.setattr(rs, 'baseline_rows', lambda: rows)
    cfg, cells = gp.cells_of('mmlupro')
    assert cfg is CFG and len(cells) == 14 and len(seen) == 14 and seen[0][:3] == ('saved', rc.FIXED, 'mmlupro/test/5')
    assert all(c['item'] is item for c in cells)  # only the items of that dataset
    assert [c['action'] for c in cells].count('no_delivery') == 1 and cells[7]['action'] == 'no_delivery'
    assert [c['previous_screened_correct'] for c in cells].count(True) == 1
    reqs = gb.requests(cells)
    assert len(reqs) == 13 and reqs[0]['prefix_tokens'] == 9 and reqs[0]['text'] == SMALL + ' online 256'
    rows[('mmlupro/test/5', SMALL, 'online', 256)]['source_ref'] = 'other'
    with pytest.raises(RuntimeError, match='belongs to another source'):
        gp.cells_of('mmlupro')
    del rows[('mmlupro/test/5', SMALL, 'online', 256)]
    with pytest.raises(RuntimeError, match='incomplete'):
        gp.cells_of('mmlupro')
    with pytest.raises(RuntimeError, match='unknown dataset'):
        gp.cells_of('gsm8k')


def test_each_dataset_has_its_own_result_file(tmp_path, models, replies, monkeypatch):
    made = tg.cells(tmp_path, models)
    monkeypatch.setattr(gp, 'STORE', tmp_path/'probe')
    monkeypatch.setattr(gp, 'cells_of', lambda dataset: (CFG, made))
    monkeypatch.setattr(rc, 'load_models', lambda cfg: (models, {SMALL: 1.0, LARGE: 1.0}))
    monkeypatch.setattr(gp.base, 'BASE', tmp_path)
    monkeypatch.setattr(MockBackend, 'close', lambda self: None, raising=False)
    assert gp.result_file('judge_path').name == 'probe-judge_path.json'
    assert gp.result_file('judge_path', 'mmlupro').name == 'probe-mmlupro-judge_path.json'
    gp.run(['judge_path'], None, 'mmlupro')
    assert len(replies) == 4 and len(gp.read_rows('judge_path', 'mmlupro')) == 4 and gp.read_rows('judge_path') == []
    assert study.read_json(gp.result_file('judge_path', 'mmlupro'))['dataset'] == 'mmlupro'
    gp.run(['judge_path'])
    assert len(replies) == 8 and len(gp.read_rows('judge_path')) == 4  # the AIME rows are asked separately
