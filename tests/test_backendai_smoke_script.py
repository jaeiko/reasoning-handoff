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
    status = json.loads(Path(str(output) + ".launch.json").read_text())
    assert status["phase"] == "finished" and status["exit_code"] == 2
    assert status["archive_published"] is True
    assert not Path(str(output) + ".zip.part").exists()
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


@pytest.mark.parametrize("stage", ["solo", "all", "online"])
@pytest.mark.parametrize("item_count", [None, 10])
def test_backendai_helper_routes_stage_and_preserves_the_controlled_config(tmp_path, stage, item_count):
    # Only shell routing is mocked; model correctness is tested separately.
    binaries = tmp_path / "bin"
    binaries.mkdir()
    python = binaries / "python"
    python.write_text(
        '#!/bin/sh\nif [ "$2" = "zipfile" ] || [ "$2" = "handoff.progress" ]; then exec '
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
    command = [
        "bash", str(ROOT / "scripts/run_backendai_smoke_v2.sh"), str(output),
        str(ROOT / "tests/fixtures/synthetic.jsonl") if item_count is None else "-", stage,
    ]
    if item_count is not None:
        command.append(str(item_count))
    subprocess.run(command, env=env, check=True, capture_output=True, text=True)
    commands = [shlex.split(line) for line in calls.read_text().splitlines()]
    invocation = next(c for c in commands if c[:3] == ["-m", "handoff.cli", "run"])
    assert invocation[invocation.index("--stage") + 1] == stage
    assert ("--both-directions" in invocation) == (stage == "online")
    has_command = {c[2] for c in commands if c[:2] == ["-m", "handoff.cli"]}
    assert ("check-solo" in has_command) == (stage != "online")
    assert ("audit" in has_command) == (stage != "solo")
    status = json.loads(Path(str(output) + ".launch.json").read_text())
    assert status["exit_code"] == 0 and status["archive_published"] is True
    assert not Path(str(output) + ".zip.part").exists()
    if item_count is not None:
        prepare = next(c for c in commands if c[:3] == ["-m", "handoff.cli", "prepare"])
        assert prepare[prepare.index("--limit") + 1] == str(item_count)
        assert prepare[prepare.index("--partition") + 1] == "pilot"
    config = json.loads((output / "run_config.json").read_text())
    assert config["models"] == ["qwen3_4b", "qwen3_8b"]
    assert config["model_pair_policy"] == "same_family"


def test_expanded_pilot_rejects_two_question_input_before_loading_gpu_and_archives_it(tmp_path):
    output = tmp_path / "wrong-count"
    env = dict(os.environ, PATH=str(Path(sys.executable).parent) + os.pathsep + os.environ["PATH"])
    result = subprocess.run([
        "bash", str(ROOT / "scripts/run_backendai_smoke_v2.sh"), str(output),
        str(ROOT / "tests/fixtures/synthetic.jsonl"), "all", "10",
    ], env=env, capture_output=True, text=True)
    assert result.returncode == 2
    assert not (output / "preflight.json").exists()
    with zipfile.ZipFile(str(output) + ".zip") as archive:
        assert json.loads(archive.read("wrong-count/run_status.json"))["exit_code"] == 2
        assert "requested 10, found 2" in archive.read("wrong-count/logs/input-count.log").decode()


@pytest.mark.parametrize("count", ["0", "-1", "True", "2.5"])
def test_invalid_pilot_count_stops_before_creating_evidence(tmp_path, count):
    output = tmp_path / "uncreated"
    result = subprocess.run([
        "bash", str(ROOT / "scripts/run_backendai_smoke_v2.sh"), str(output), "-", "all", count,
    ], capture_output=True, text=True)
    assert result.returncode == 2 and not output.exists()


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


def test_explicit_context_config_is_preserved_in_failure_archive(tmp_path):
    output = tmp_path / "context"
    env = dict(os.environ, PATH=str(Path(sys.executable).parent) + os.pathsep + os.environ["PATH"])
    result = subprocess.run([
        "bash", str(ROOT / "scripts/run_backendai_smoke_v2.sh"), str(output),
        str(tmp_path / "missing.jsonl"), "all", "70",
        str(ROOT / "configs/pilot_qwen3_4b_8b_context.json"),
    ], env=env, capture_output=True, text=True)
    assert result.returncode == 2
    with zipfile.ZipFile(str(output) + ".zip") as archive:
        config = json.loads(archive.read("context/run_config.json"))
    assert config["provider_max_new_tokens"] == 40960
    assert config["fit_context"] is True and config["source_failure_policy"] == "record"
