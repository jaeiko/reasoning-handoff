import os
from pathlib import Path
import subprocess
import sys

import pytest


ROOT = Path(__file__).parents[1]


def detection(tmp_path, runtime, driver="", toolkit="", override=None, argument=None):
    modules = tmp_path / "modules"
    modules.mkdir()
    (modules / "torch.py").write_text(
        "raise ImportError('fixture missing torch')\n" if runtime == "missing" else
        "from types import SimpleNamespace\nversion = SimpleNamespace(cuda=" + repr(runtime) + ")\n"
    )
    binaries = tmp_path / "bin"
    binaries.mkdir()
    (binaries / "python").symlink_to(sys.executable)
    for command, version, label in (
        ("nvidia-smi", driver, "CUDA Version: "), ("nvcc", toolkit, "release "),
    ):
        path = binaries / command
        path.write_text("#!/bin/sh\n" + (
            "printf '%s\\n' '" + label + version + "'\n" if version else "exit 1\n"
        ))
        path.chmod(0o755)
    env = dict(os.environ, PATH=str(binaries) + os.pathsep + os.environ["PATH"],
               PYTHONPATH=str(modules))
    env.pop("HANDOFF_DEP_PROFILE", None)
    if override is not None:
        env["HANDOFF_DEP_PROFILE"] = override
    args = ["bash", str(ROOT / "scripts/detect_gpu_profile.sh")]
    if argument is not None:
        args.append(argument)
    return subprocess.run(args, env=env, capture_output=True, text=True)


@pytest.mark.parametrize("runtime,driver,mode,expected", [
    ("13.0", "13.0", None, "gpu"),
    ("12.8", "13.0", None, "gpu-cu128"),
    (None, "12.8", "--hardware", "gpu-cu128"),
    ("missing", "13.0", "--hardware", "gpu"),
    (None, "12.9", "--hardware", "gpu-cu128"),
    (None, "14.0", "--hardware", "gpu"),
])
def test_runtime_and_hardware_selection_are_distinct(tmp_path, runtime, driver, mode, expected):
    result = detection(tmp_path, runtime, driver, argument=mode)
    assert result.returncode == 0 and result.stdout.strip() == expected


@pytest.mark.parametrize("runtime,driver,mode", [
    (None, "13.0", None), ("missing", "13.0", None),
    ("12.6", "13.0", None), ("13.0", "12.8", None),
    (None, "", "--hardware"), (None, "12.6", "--hardware"),
])
def test_invalid_runtime_and_driver_never_silently_pass(tmp_path, runtime, driver, mode):
    result = detection(tmp_path, runtime, driver, argument=mode)
    assert result.returncode != 0 and not result.stdout.strip()


def test_argument_precedence_and_local_profile_validation(tmp_path):
    result = detection(tmp_path, "12.8", "13.0", override="gpu", argument="gpu-cu128")
    assert result.returncode == 0 and result.stdout.strip() == "gpu-cu128"


@pytest.mark.parametrize("runtime,driver,override,mode", [
    (None, "13.0", "gpu", None),
    ("12.8", "13.0", "gpu", None),
    (None, "12.8", "gpu", "--hardware"),
    ("13.0", "13.0", "invalid", None),
])
def test_local_override_cannot_bypass_actual_runtime_or_driver(tmp_path, runtime, driver, override, mode):
    result = detection(tmp_path, runtime, driver, override=override, argument=mode)
    assert result.returncode == 1 and not result.stdout.strip()


@pytest.mark.parametrize("override,argument,expected", [
    ("auto", None, "gpu-cu128"),
    ("auto", "--hardware", "gpu"),
    ("gpu", "auto", "gpu-cu128"),
])
def test_auto_means_no_explicit_profile(tmp_path, override, argument, expected):
    result = detection(tmp_path, "12.8", "13.0", override=override, argument=argument)
    assert result.returncode == 0 and result.stdout.strip() == expected
