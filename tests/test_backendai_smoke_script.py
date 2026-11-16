import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import zipfile
import shlex

import pytest


ROOT = Path(__file__).parents[1]


def test_failed_smoke_preserves_exit_status_archives_evidence_and_never_overwrites(tmp_path):
    output = tmp_path / "pilot"
    command = ["bash", str(ROOT / "scripts/run_backendai_smoke_v2.sh"),
               str(output), str(tmp_path / "missing-items.jsonl")]
    env = dict(os.environ, PATH=str(Path(sys.executable).parent) + os.pathsep + os.environ["PATH"])
    result = subprocess.run(command, env=env, capture_output=True, text=True)
    assert result.returncode == 2
    archive = Path(str(output) + ".zip")
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None
        assert json.loads(z.read("pilot/run_status.json"))["exit_code"] == 2
        assert "does not exist" in z.read("pilot/logs/input-error.log").decode()
        assert json.loads(z.read("pilot/run_config.json"))["provider_max_new_tokens"] == 32768
        assert json.loads(z.read("pilot/run_config.json"))["models"] == ["qwen3_4b", "qwen3_8b"]
    before = hashlib.sha256(archive.read_bytes()).digest()
    repeat = subprocess.run(command, env=env, capture_output=True, text=True)
    assert repeat.returncode == 2
    assert hashlib.sha256(archive.read_bytes()).digest() == before


@pytest.mark.parametrize("stage", ["solo", "all"])
def test_backendai_helper_routes_stage_and_preserves_the_controlled_config(tmp_path, stage):
    # Only shell routing is mocked; model correctness is tested separately.
    binaries = tmp_path / "bin"
    binaries.mkdir()
    python = binaries / "python"
    python.write_text(
        '#!/bin/sh\nif [ "$2" = "zipfile" ]; then exec '
        + shlex.quote(sys.executable) + ' "$@"; fi\n'
        + 'if [ "$1" = "-" ]; then printf "13.0\\n"; exit 0; fi\n'
        + 'printf "%s\\n" "$*" >> "$TEST_CALLS"\n'
    )
    python.chmod(0o755)
    smi = binaries / "nvidia-smi"
    smi.write_text("#!/bin/sh\nprintf 'CUDA Version: 13.0\\n'\n")
    smi.chmod(0o755)
    output = tmp_path / "routed"
    calls = tmp_path / "calls.log"
    env = dict(os.environ, PATH=str(binaries) + os.pathsep + os.environ["PATH"],
               TEST_CALLS=str(calls), HANDOFF_DEP_PROFILE="gpu")
    subprocess.run([
        "bash", str(ROOT / "scripts/run_backendai_smoke_v2.sh"), str(output),
        str(ROOT / "tests/fixtures/synthetic.jsonl"), stage,
    ], env=env, check=True, capture_output=True, text=True)
    commands = [shlex.split(line) for line in calls.read_text().splitlines()]
    invocation = next(c for c in commands if c[:3] == ["-m", "handoff.cli", "run"])
    assert invocation[invocation.index("--stage") + 1] == stage
    config = json.loads((output / "run_config.json").read_text())
    assert config["models"] == ["qwen3_4b", "qwen3_8b"]
    assert config["model_pair_policy"] == "same_family"


def test_gpu_profile_failure_still_archives_evidence(tmp_path):
    # Detection runs after the EXIT trap, so its failure must leave run_status and the ZIP.
    output = tmp_path / "pilot"
    env = dict(os.environ, PATH=str(Path(sys.executable).parent) + os.pathsep + os.environ["PATH"],
               HANDOFF_DEP_PROFILE="not-a-profile")
    result = subprocess.run([
        "bash", str(ROOT / "scripts/run_backendai_smoke_v2.sh"), str(output),
        str(ROOT / "tests/fixtures/synthetic.jsonl"), "solo",
    ], env=env, capture_output=True, text=True)
    assert result.returncode == 1
    with zipfile.ZipFile(Path(str(output) + ".zip")) as z:
        assert json.loads(z.read("pilot/run_status.json"))["exit_code"] == 1
        assert "HANDOFF_DEP_PROFILE" in z.read("pilot/logs/gpu-profile.log").decode()
