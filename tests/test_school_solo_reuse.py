import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/school_gpu_20261129/continuous_time"))
from reuse_solo_controls import publish_if_missing


class Store:
    def __init__(self, root):
        self.root = root

    def path(self, role, key):
        return self.root / role / key

    def save(self, role, key, row):
        path = self.path(role, key)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(row))

    def read(self, role, key):
        path = self.path(role, key)
        return json.loads(path.read_text()) if path.exists() else None


@pytest.mark.parametrize("concurrent", [False, True])
def test_import_never_replaces_a_completed_control(tmp_path, monkeypatch, concurrent):
    native = Store(tmp_path / "native")
    staging = Store(tmp_path / "staging")
    old = {"archive_record": "verified old receipt"}
    new = {"record_digest": "fresh result"}
    if concurrent:
        stage_save = staging.save

        def finish_native_request(role, key, row):
            stage_save(role, key, row)
            native.save(role, key, new)

        monkeypatch.setattr(staging, "save", finish_native_request)
    expected = new if concurrent else old
    assert publish_if_missing(native, staging, "abc", old) == expected
    assert publish_if_missing(native, staging, "abc", {"other": 1}) == expected
    assert native.read("controls", "abc") == expected
