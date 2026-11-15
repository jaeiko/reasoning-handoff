from concurrent.futures import ThreadPoolExecutor

import pytest

from handoff.core import atomic_json, read_json


def test_concurrent_report_writers_publish_whole_json_and_clean_their_own_temps(tmp_path):
    path = tmp_path / "audit.json"
    values = [{"writer": n, "payload": str(n) * 10000} for n in range(12)]
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(lambda value: atomic_json(path, value), values))
    assert read_json(path) in values
    assert list(tmp_path.iterdir()) == [path]


def test_serialization_failure_preserves_previous_snapshot_and_cleans_temp(tmp_path):
    path = tmp_path / "snapshot.json"
    atomic_json(path, {"saved": True})
    with pytest.raises(TypeError):
        atomic_json(path, {"cannot_serialize": object()})
    assert read_json(path) == {"saved": True}
    assert list(tmp_path.iterdir()) == [path]
