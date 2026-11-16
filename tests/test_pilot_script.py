import os
import shlex
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1]


@pytest.mark.parametrize("dataset", [None, "mmlupro", "zebralogic", "aime2025"])
def test_pilot_helper_passes_selected_dataset_and_preserves_default_paths(tmp_path, dataset):
    project = tmp_path / "project"
    (project / "scripts").mkdir(parents=True)
    if dataset == "zebralogic":
        legacy = project / "data/pilot_zebralogic_2.jsonl"
        legacy.parent.mkdir()
        legacy.write_text("Legacy file with text answers\n")
    shutil.copyfile(ROOT / "scripts/run_pilot.sh", project / "scripts/run_pilot.sh")
    shutil.copyfile(ROOT / "scripts/detect_gpu_profile.sh",
                    project / "scripts/detect_gpu_profile.sh")
    binaries = tmp_path / "bin"
    binaries.mkdir()
    python = binaries / "python"
    python.write_text('#!/bin/sh\nif [ "$1" = "-" ]; then printf "13.0\\n"; exit 0; fi\n'
                      'printf "%s\\n" "$*" >> "$TEST_CALLS"\n')
    python.chmod(0o755)
    smi = binaries / "nvidia-smi"
    smi.write_text("#!/bin/sh\nprintf 'CUDA Version: 13.0\\n'\n")
    smi.chmod(0o755)
    calls = tmp_path / "calls.txt"
    # A fake interpreter tests shell argument routing, not a real Conda/GPU setup.
    env = dict(
        os.environ,
        PATH=str(binaries) + os.pathsep + os.environ["PATH"],
        CONDA_DEFAULT_ENV="urp",
        TEST_CALLS=str(calls),
        HANDOFF_DEP_PROFILE="gpu",
    )
    command = ["bash", str(project / "scripts/run_pilot.sh"), "smoke", "config.json", "pilot"]
    if dataset is not None:
        command.append(dataset)
    subprocess.run(command, env=env, check=True, capture_output=True, text=True)
    selected = dataset or "logiqa"
    commands = [shlex.split(line) for line in calls.read_text().splitlines()]
    prepare = next(c for c in commands if c[:3] == ["-m", "handoff.cli", "prepare"])
    run = next(c for c in commands if c[:3] == ["-m", "handoff.cli", "run"])
    suffix = "_choice_labels" if selected == "zebralogic" else ""
    data_path = f"data/pilot_{selected}_2{suffix}.jsonl"
    assert prepare[prepare.index("--dataset") + 1] == selected
    assert prepare[prepare.index("--output") + 1] == data_path
    assert run[run.index("--data") + 1] == data_path
    assert run[run.index("--output") + 1] == f"runs/pilot_{selected}_smoke"


def test_pilot_helper_rejects_unknown_dataset_before_running_python(tmp_path):
    result = subprocess.run(
        ["bash", str(ROOT / "scripts/run_pilot.sh"), "smoke", "config.json", "pilot", "typo"],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 2
    assert "지원하는 파일럿 데이터" in result.stderr
