"""CPU-only checks for followup_run.py against the pinned 8fbd2d07 library (mock models, no GPU).

    URP_FOLLOWUP_LIBRARY=<8fbd2d07 checkout>/src python -m pytest -q -p no:cacheprovider review-1213/test_followup_run.py
"""
import csv
import os

import pytest

if not os.environ.get('URP_FOLLOWUP_LIBRARY'):
    pytest.skip('needs the pinned 8fbd2d07 library in URP_FOLLOWUP_LIBRARY', allow_module_level=True)

import followup_run as fr
import test_steps_run as ts
from test_gate_run import models  # noqa: F401  (fixture)
from test_steps_run import desk  # noqa: F401  (fixture)

gr, sr, cr, study, ctl, gp = fr.gr, fr.sr, fr.cr, fr.study, fr.ctl, fr.gp
SMALL, LARGE = study.MODEL_KEYS
ITEM = dict(id='gpqa/diamond/7', dataset='gpqa', question='Which one?\n(A) red\n(B) blue\n(C) green\n(D) white',
            answer='B', kind='choice')
CFG = dict(ts.CFG, gpqa=next(iter(ts.CFG.values())))


@pytest.fixture
def lab(desk, monkeypatch):  # noqa: F811
    desk.mine = {m: fr.Records(desk.root/m, 'followup-fp') for m in study.MODEL_KEYS}
    monkeypatch.setattr(gp, 'next_token', lambda model, prompt, chunk, ids: dict(
        logp={i: -1.0 - i / 1000 for i in ids}, top=ids[0], top_logp=-1.0, input_tokens=len(prompt.encode()), seconds=1.0))
    for spec in gp.PROBES.values():
        monkeypatch.setitem(spec, 'positive', ('Yes', 'yes'))
        monkeypatch.setitem(spec, 'negative', ('No', 'no'))
    monkeypatch.setattr(fr, 'CAPS', (20, 40, 9999))
    return desk


def go(lab, model, task, item=ITEM, **kw):
    return fr.work(lab.mine[model], lab.mine[fr.other(model)], lab.models, CFG, [item], model, task, **kw)


def prompts(lab):
    return [s['res']['stages'][0]['prompt'] for s in lab.solved]


def test_self_differs_from_the_cross_handoff_by_the_receiver_only(lab):
    ts.go(lab, SMALL, ('provider',), items=(ts.ITEM,))
    lab.solved.clear()
    ts.go(lab, LARGE, ('reviewed', 'immediate'), items=(ts.ITEM,))
    cross = prompts(lab)
    lab.solved.clear()
    done = go(lab, SMALL, 'self', ts.ITEM, sources=lab.store[SMALL])
    assert prompts(lab) == cross and len(cross) == 20 and done['failures'] == []
    assert {s['model'] for s in lab.solved} == {SMALL}
    assert all(cr.CUES['user'][SMALL] in p for p in cross[::2]) and all(ctl.STOP_INSTRUCTION in p for p in cross[1::2])


def test_self_drops_the_aime_steps_that_hold_the_answer(lab):
    lab.texts[SMALL] = ts.steps(answer_at=4)
    ts.go(lab, SMALL, ('provider',), items=(ts.ITEM,))
    done = go(lab, SMALL, 'self', ts.ITEM, sources=lab.store[SMALL])
    assert done['generated'] == dict(reviewed=3, immediate=3) and done['skipped'] == dict(exposed=7)


def test_the_cuts_are_exact_prefixes_and_a_shared_prefix_is_one_request(lab):
    go(lab, SMALL, 'alone')
    source = lab.mine[SMALL].read('alone', fr.key_of('alone', ITEM, SMALL))
    tok = lab.models[SMALL].tokenizer
    found = {c: p for p in fr.cuts(source, tok) for c in p['cells']}
    assert found['online:20']['text'] == tok.decode(source['ids'][:20]) and found['online:20']['tokens'] == 20
    assert found['online:20']['seconds'] == source['token_us'][19] / 1e6
    assert found['online:9999'] is found['offline:100'] and found['offline:100']['whole']
    assert not found['online:20']['whole'] and not found['offline:50']['whole']
    for pct in (25, 50, 75):
        if f'offline:{pct}' in found:
            assert found[f'offline:{pct}']['tokens'] <= len(source['ids']) * pct / 100
    assert not any(c.startswith('offline') for p in fr.cuts(dict(source, natural_close=False), tok) for c in p['cells'])


def test_the_receiver_requests_have_the_format_of_the_earlier_runs(lab):
    go(lab, SMALL, 'alone')
    lab.solved.clear()
    source = lab.mine[SMALL].read('alone', fr.key_of('alone', ITEM, SMALL))
    points = fr.cuts(source, lab.models[SMALL].tokenizer)
    for task in ('reviewed', 'immediate', 'judge'):
        assert go(lab, LARGE, task)['failures'] == []
    n, made = len(points), prompts(lab)
    assert len(made) == 3 * n
    for p, rev, now, plain in zip(points, made[:n], made[n:2 * n], made[2 * n:]):
        assert rev.endswith('<think>\n' + p['text'] + cr.CUES['user'][SMALL])
        assert ctl.STOP_INSTRUCTION + '\n</think>\n\n' in now
        assert plain.endswith('<think>\n' + p['text'] + ('\n' if p['whole'] else ''))
    again = go(lab, LARGE, 'reviewed')
    assert again['generated'] == {} and len(prompts(lab)) == 3 * n
    row = lab.mine[LARGE].read('reviewed', fr.key_of('reviewed', ITEM, LARGE, SMALL, 'cut', points[0]['prefix_sha']))
    assert row['provider'] == SMALL and row['receiver'] == LARGE and row['provider_record'] == source['record_digest']


def test_gpqa_steps_keep_every_step_and_direct_answers_with_a_closed_thinking(lab):
    for m in (SMALL, LARGE):
        assert go(lab, m, 'provider')['generated'] == dict(provider=1)
    assert go(lab, LARGE, 'steps')['generated'] == dict(reviewed=10, immediate=10)
    assert go(lab, LARGE, 'self')['generated'] == dict(reviewed=10, immediate=10)
    lab.solved.clear()
    go(lab, SMALL, 'direct')
    assert prompts(lab)[0].endswith('<think>\n' + ctl.STOP_INSTRUCTION + '\n</think>\n\n')


def test_a_missing_source_is_counted_and_a_failed_request_is_not_saved(lab, monkeypatch):
    assert go(lab, LARGE, 'reviewed')['skipped'] == dict(no_source=1)
    monkeypatch.setattr(fr, 'direct', lambda *a: 1 / 0)
    assert len(go(lab, LARGE, 'direct')['failures']) == 1
    assert lab.mine[LARGE].read('direct', fr.key_of('direct', ITEM, LARGE)) is None


def test_the_items_keep_the_right_option_and_the_order_is_fixed(tmp_path):
    path = tmp_path/'g.csv'
    with path.open('w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['Question', 'Correct Answer', 'Incorrect Answer 1', 'Incorrect Answer 2', 'Incorrect Answer 3',
                    'High-level domain'])
        for i in range(30):
            w.writerow([f'Q{i}?', f'right{i}\n', f'x{i}', f'y{i}', f'z{i}', 'Physics'])
    items = fr.items_of(path)
    assert items == fr.items_of(path) and {i['answer'] for i in items} == set('ABCD')
    for i in items:
        n = i['id'].split('/')[-1]
        assert f"({i['answer']}) right{n}" in i['question'].split('\n')
    assert len(items) == 29 and 'gpqa/diamond/25' not in {i['id'] for i in items}
    assert [i['id'] for i in items] != sorted(i['id'] for i in items)


def test_a_marker_covers_the_items_it_names(tmp_path):
    assert not fr.ready(tmp_path, 'gpqa', 'alone', ['a'])
    study.atomic_json(fr.marker(tmp_path, 'gpqa', 'alone'), dict(items=['a']))
    assert fr.ready(tmp_path, 'gpqa', 'alone', ['a']) and not fr.ready(tmp_path, 'gpqa', 'alone', ['a', 'b'])


def test_more_questions_run_every_stage_with_the_caps_of_their_dataset(lab, monkeypatch):
    import followup_more as fm
    monkeypatch.setattr(fm, 'CAPS', {fm.MMLU: (10, 20, 30), fm.GPQA: (40, 50, 60)})
    monkeypatch.setattr(fr, 'WAIT_SECONDS', 0)
    data = {fm.MMLU: [dict(ITEM, id='mmlupro/test/1', dataset='mmlupro')], fm.GPQA: [ITEM]}
    cfg = dict(CFG, mmlupro=CFG['gpqa'])
    sources = {t for t in fr.NEEDS.values()}
    for d, items in data.items():  # the other model has finished its sources
        for t in sources:
            assert fr.work(lab.mine[LARGE], lab.mine[SMALL], lab.models, cfg, items, LARGE, t)['failures'] == []
            study.atomic_json(fr.marker(lab.mine[LARGE].root, d, t), dict(items=[items[0]['id']]))
    done = fm.stages(lab.mine[SMALL], lab.mine[LARGE], lab.models, cfg, data, SMALL)
    assert list(done) == [d + ' ' + t for d, tasks in fm.STAGES for t in tasks]
    assert all(v['failures'] == [] and sum(v['generated'].values()) > 0 for v in done.values())
    assert done['mmlupro steps']['generated'] == done['gpqa self']['generated'] == dict(reviewed=10, immediate=10)
    assert fr.CAPS == (40, 50, 60)


def test_only_new_and_readable_questions_are_added():
    import followup_more as fm
    torn = dict(ITEM, question='Which?\n(B) in the text\n' + ITEM['question'])
    new = dict(ITEM, question='New? ' + ITEM['question'])
    assert fm.usable([ITEM, torn, new, dict(new)], {ITEM['question']}) == [new]
