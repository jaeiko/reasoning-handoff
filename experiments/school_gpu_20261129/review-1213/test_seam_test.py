"""CPU-only checks for seam_test.py against the pinned 8fbd2d07 library (mock models, no GPU)."""
import os
import sys
from pathlib import Path

import pytest

LIB = os.environ.get('URP_FOLLOWUP_LIBRARY')
if not LIB:
    pytest.skip('needs the pinned 8fbd2d07 library in URP_FOLLOWUP_LIBRARY', allow_module_level=True)
HERE = Path(__file__).resolve().parent
sys.path[:0] = [LIB, str(HERE), str(HERE.parent/'review-1209')]

import gate_run as gr
import seam_test as st
import study
from test_gate_run import AIME, CFG, LARGE, bench, models  # noqa: F401  (fixtures)


def test_direct_is_the_pinned_request_without_the_line_break_and_the_pinned_prompt_is_put_back(bench):
    pinned = st.ctl.think_prompt
    item, reqs = gr.by_item(bench.cells, LARGE)[bench.cells[0]['item']['id']]
    req = reqs[0]
    made = {seam: st.continue_from(bench.models, CFG, item, LARGE, req['text'], seam) for seam in st.SEAMS}
    asked = [s for s in bench.solved if s['prefix'] == req['text']][-2:]
    newline, direct = (s['res']['stages'][0]['prompt'] for s in asked)
    assert newline == pinned(bench.models[LARGE].tokenizer, bench.models[LARGE].spec, study.question_prompt(item, 3),
                             req['text'])
    assert newline.endswith(req['text'] + '\n') and direct == newline[:-1] and direct.endswith(req['text'])
    assert st.ctl.think_prompt is pinned
    assert made['newline']['seam'] == 'newline' and made['direct']['seam'] == 'direct'
    assert made['newline']['prompt_sha'] != made['direct']['prompt_sha']
    assert all(m['sent'] and m['seed'] == 17 and m['receiver'] == LARGE for m in made.values())
    with pytest.raises(Exception):
        st.continue_from(bench.models, CFG, item, LARGE, req['text'], 'other')
    assert st.ctl.think_prompt is pinned


def test_only_a_reasoning_that_is_cut_partway_is_asked():
    assert st.whole(dict(cells=['offline:100'], prefix_tokens=1800))
    assert st.whole(dict(cells=['online:1024', 'offline:100'], prefix_tokens=900))
    assert not st.whole(dict(cells=['online:1024'], prefix_tokens=1024))
    assert not st.whole(dict(cells=['offline:75'], prefix_tokens=1350))
    assert not st.whole(dict(cells=['online:512', 'offline:100'], prefix_tokens=512))
