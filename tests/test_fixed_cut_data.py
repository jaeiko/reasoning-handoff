"""Validate a pinned cohort without network access."""

import hashlib
import json

import pytest

from handoff.core import atomic_json, digest
from handoff.data import HF_DATA
from handoff.fixed_cuts import run


def test_protocol_uses_original_held_cohort():
    for ds, expected_split, count in (("aime2025", "test", 30), ("mmlupro", "validation", 70)):
        ref = run.COHORT[ds]
        assert (ref["repo"], ref["revision"]) == HF_DATA[ds][:2]
        assert (ref["split"], ref["n"]) == (expected_split, count)
    assert run.SELECTION_SEED == 20261022 and run.CONFIG["seeds"] == [17]


def test_sources_must_match_and_failed_preparation_is_recoverable(tmp_path, monkeypatch):
    cohort = {}
    expected = {}
    for ds, ref in run.COHORT.items():
        item = dict(
            id=ds + "/fixture/0", dataset=ds, question="Which number?", answer="2", kind="integer"
        )
        encoded = (json.dumps(item) + "\n").encode()
        cohort[ds] = {
            **ref,
            "n": 1,
            "content_digest": digest([item]),
            "sha256": hashlib.sha256(encoded).hexdigest(),
        }
        expected[ds] = (item, encoded)
    monkeypatch.setattr(run, "COHORT", cohort)

    def fetch(ds, path, n, selection, partition):
        assert partition == "pilot" and selection == 20261022 and n == 1
        item, encoded = expected[ds]
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_bytes(encoded)
        atomic_json(
            str(path) + ".meta.json",
            dict(
                ids=[item["id"]],
                source=cohort[ds],
                content_sha256=digest([item]),
                selection_seed=selection,
                count=1,
            ),
        )

    def interrupted(ds, *args):
        if ds == "mmlupro":
            raise ConnectionError("download interrupted")
        return fetch(ds, *args)

    monkeypatch.setattr(run, "fetch_dataset", interrupted)
    with pytest.raises(ConnectionError):
        run.prepare(tmp_path)
    assert not (tmp_path / "inputs").exists() and not (tmp_path / "protocol.json").exists()
    monkeypatch.setattr(run, "fetch_dataset", fetch)
    items, _, fingerprint = run.prepare(tmp_path)
    assert {k: len(v) for k, v in items.items()} == {"aime2025": 1, "mmlupro": 1}
    monkeypatch.setattr(run, "fetch_dataset", lambda *a: pytest.fail("cache re-downloaded"))
    assert run.prepare(tmp_path)[2] == fingerprint
    path = tmp_path / "inputs" / "mmlupro.jsonl"
    path.write_bytes(path.read_bytes().replace(b"Which", b"What"))
    with pytest.raises(RuntimeError, match="Original school questions"):
        run.prepare(tmp_path)
