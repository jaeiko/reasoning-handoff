"""Check the exact files used for the school's AIME re-audit and handoff queue."""

import hashlib
import json
from pathlib import Path


RELEASE = Path(__file__).resolve().parents[1] / "experiments" / "school_gpu_20261129"
MANIFEST_SHA256 = "9c7ff9610ef811e68c38da07b0726682a38eb5b7e4450cd898f82b18d2c07464"


def test_school_release_matches_deployed_files():
    manifest = (RELEASE / "release-files.json").read_bytes()
    assert hashlib.sha256(manifest).hexdigest() == MANIFEST_SHA256
    for name, expected in json.loads(manifest).items():
        assert hashlib.sha256((RELEASE / name).read_bytes()).hexdigest() == expected, name


def test_school_detector_distinguishes_subtraction_from_a_final_answer(monkeypatch):
    monkeypatch.syspath_prepend(str(RELEASE))
    from measurement.exposure import exposure_audit

    prompt = "(208 - 104)"
    previous = exposure_audit(prompt, "104", "integer", version=6)
    current = exposure_audit(prompt, "104", "integer", version=7)
    assert not previous["gold_surface_match"]
    assert current["gold_surface_match"] and not current["gold_selection_candidate"]

    final_value = exposure_audit("I think the answer is 104.", "104", "integer")
    assert final_value["gold_selection_candidate"]
