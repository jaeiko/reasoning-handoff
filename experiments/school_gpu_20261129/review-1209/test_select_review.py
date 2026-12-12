"""The two rules that decide which review prompt goes into the full run."""
import json
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import select_review as sel


def save(store, name, rows):
    (store/('outcome-'+name+'.json')).write_text(json.dumps(dict(rows=[
        dict(receiver=receiver, prefix_sha=sha, group=group, correct=correct)
        for receiver, sha, group, correct in rows])), encoding='utf-8')


@pytest.fixture
def store(tmp_path, monkeypatch):
    monkeypatch.setattr(sel, 'STORE', tmp_path)
    return tmp_path


def test_guard_allows_no_more_losses_than_the_second_seed(store):
    save(store, 'plain_s18', [('8b', 'a', 'right_track', True), ('8b', 'b', 'right_track', False),
                              ('4b', 'a', 'right_track', True), ('8b', 'z', 'repairable', False)])
    save(store, 'same', [('8b', 'a', 'right_track', False), ('8b', 'b', 'right_track', True),
                         ('4b', 'a', 'right_track', True)])
    save(store, 'worse', [('8b', 'a', 'right_track', False), ('8b', 'b', 'right_track', False),
                          ('4b', 'a', 'right_track', True), ('8b', 'z', 'repairable', True)])
    save(store, 'partial', [('8b', 'a', 'right_track', True), ('8b', 'b', 'right_track', True)])
    assert sel.guard('same') == (True, 2, 2, 3)
    assert sel.guard('worse') == (False, 1, 2, 3)
    for name in ('partial', 'missing'):
        with pytest.raises(RuntimeError, match='do not cover'):
            sel.guard(name)


def test_choose_needs_two_more_right_answers_on_the_prefixes_both_ran(store):
    save(store, 'first', [('8b', p, 'repairable', p == 'b') for p in 'abcdefghij'])
    save(store, 'two_more', [('8b', p, 'repairable', p in 'acd') for p in 'abcde'] + [('8b', 'x', 'right_track', True)])
    save(store, 'one_more', [('8b', p, 'repairable', p in 'ac') for p in 'abcde'])
    save(store, 'elsewhere', [('8b', p, 'repairable', True) for p in 'xyz'])
    assert sel.choose('two_more', 'first') == ('two_more', 3, 1, 5)
    assert sel.choose('one_more', 'first') == ('first', 2, 1, 5)
    for name in ('elsewhere', 'missing'):
        with pytest.raises(RuntimeError, match='no repairable prefix'):
            sel.choose(name, 'first')


def test_command_line_prints_the_choice_last_and_exits_by_the_guard(tmp_path):
    script = tmp_path/'review-1209'/'select_review.py'
    script.parent.mkdir()
    script.write_text((HERE/'select_review.py').read_text(encoding='utf-8'), encoding='utf-8')
    store = script.parent/'calibration-1211'
    store.mkdir()
    save(store, 'plain_s18', [('8b', 'a', 'right_track', True)])
    save(store, 'first', [('8b', 'a', 'right_track', True)] + [('8b', p, 'repairable', False) for p in 'bcd'])
    save(store, 'new', [('8b', 'a', 'right_track', False)] + [('8b', p, 'repairable', True) for p in 'bc'])

    def call(*args):
        return subprocess.run([sys.executable, str(script), *args], capture_output=True, text=True)
    assert call('choose', 'new', 'first').stdout.splitlines()[-1] == 'new'
    assert call('choose', 'first', 'new').stdout.splitlines()[-1] == 'new'
    assert call('guard', 'first').returncode == 0 and call('guard', 'new').returncode == 1
    assert call('choose', 'absent', 'first').returncode != 0 and call('guard', 'absent').returncode != 0
