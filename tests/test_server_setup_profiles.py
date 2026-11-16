import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest


ROOT = Path(__file__).parents[1]


def setup_fixture(tmp_path, environment="venv"):
    project = tmp_path / "project"
    scripts = project / "scripts"
    scripts.mkdir(parents=True)
    for name in ("server_setup.sh", "detect_gpu_profile.sh", "install_cu128.sh"):
        shutil.copyfile(ROOT / "scripts" / name, scripts / name)
    shutil.copyfile(ROOT / "pyproject.toml", project / "pyproject.toml")
    shutil.copytree(ROOT / "src", project / "src", ignore=shutil.ignore_patterns("__pycache__"))
    binaries = project / ".venv-cu128/bin"
    binaries.mkdir(parents=True)
    interpreter = binaries / "python"
    # No pip installation or GPU access is performed. Metadata bootstrap runs
    # with real Python; this fixture records package-manager orchestration.
    interpreter.write_text(
        "#!" + sys.executable + "\n"
        "import json, os, sys\n"
        'with open(os.environ["SETUP_TEST_CALLS"], "a") as f:\n'
        '    f.write(json.dumps({"args": sys.argv[1:], "constraint": os.environ.get("PIP_CONSTRAINT"), '
        '"build": os.environ.get("PIP_BUILD_CONSTRAINT"), "cert": os.environ.get("PIP_CERT")}) + "\\n")\n'
        'if sys.argv[1:2] == ["-c"] and "tomllib" in sys.argv[2]:\n'
        '    os.execv(sys.executable, [sys.executable, *sys.argv[1:]])\n'
        'if sys.argv[1:] == ["-"] or (sys.argv[1:2] == ["-c"] and "torch.version.cuda" in sys.argv[2]):\n'
        '    print(os.environ.get("SETUP_TEST_CUDA", "12.8"))\n'
        'if sys.argv[1:4] == ["-m", "pip", "install"] and os.environ.get("SETUP_TEST_FAIL"):\n'
        '    raise SystemExit(9)\n'
    )
    interpreter.chmod(0o755)
    activate = binaries / "activate"
    activate.write_text(
        'export VIRTUAL_ENV="' + str(project / ".venv-cu128") + '"\n'
        'export PATH="' + str(binaries) + ':$PATH"\n'
    )
    nvidia = binaries / "nvidia-smi"
    nvidia.write_text("#!/bin/sh\nprintf 'fixture GPU, CUDA Version: 13.0\\n'\n")
    nvidia.chmod(0o755)
    subprocess.run(["git", "init", str(project)], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(project), "add", "pyproject.toml"], check=True)
    subprocess.run([
        "git", "-C", str(project), "-c", "user.name=fixture",
        "-c", "user.email=fixture@example.invalid", "commit", "-m", "fixture",
    ], check=True, capture_output=True)
    calls = tmp_path / "calls.jsonl"
    env = dict(os.environ, PATH=str(binaries) + os.pathsep + os.environ["PATH"],
               SETUP_TEST_CALLS=str(calls), PIP_CONSTRAINT="/vendor/constraints.txt",
               PIP_BUILD_CONSTRAINT="/vendor/build.txt", PIP_CERT="/trust/custom.pem")
    env.pop("HANDOFF_DEP_PROFILE", None)
    if environment == "venv":
        env["VIRTUAL_ENV"] = str(project / ".venv-cu128")
        env.pop("CONDA_DEFAULT_ENV", None)
    else:
        env.pop("VIRTUAL_ENV", None)
        env["CONDA_DEFAULT_ENV"] = "urp_qwen_smoke" if environment == "conda_smoke" else "urp"
    return project, calls, env


@pytest.mark.parametrize("environment", ["venv", "conda", "conda_smoke"])
@pytest.mark.parametrize("profile,wheel", [("gpu", "2.14.1+cu130"), ("gpu-cu128", "2.11.0+cu128")])
def test_shared_installer_selects_correct_wheel_and_scopes_constraints(
    tmp_path, environment, profile, wheel,
):
    project, calls, env = setup_fixture(tmp_path, environment)
    env["SETUP_TEST_CUDA"] = "13.0" if profile == "gpu" else "12.8"
    result = subprocess.run([
        "bash", str(project / "scripts/server_setup.sh"), "config.json", profile,
    ], env=env, check=True, capture_output=True, text=True)
    actual = [json.loads(line) for line in calls.read_text().splitlines()]
    installs = [c for c in actual if c["args"][:3] == ["-m", "pip", "install"]]
    assert len(installs) == 3
    assert installs[1]["args"] == [
        "-m", "pip", "install", "torch==" + wheel, "--index-url",
        "https://download.pytorch.org/whl/" + wheel.split("+")[1],
    ]
    assert installs[2]["args"][-1] == ".[" + profile + ",dev]"
    expected = "/dev/null" if environment == "venv" else "/vendor/constraints.txt"
    assert all(c["constraint"] == expected for c in installs)
    assert all(c["build"] == ("/dev/null" if environment == "venv" else "/vendor/build.txt")
               for c in installs)
    assert all(c["cert"] == "/trust/custom.pem" for c in installs)
    preflight = next(c["args"] for c in actual if c["args"][:3] == ["-m", "handoff.cli", "preflight"])
    assert preflight[preflight.index("--dependency-profile") + 1] == profile
    assert env["PIP_CONSTRAINT"] == "/vendor/constraints.txt"
    assert "사전 점검 완료" in result.stdout


def test_compatibility_entrypoint_uses_shared_cu128_setup(tmp_path):
    project, calls, env = setup_fixture(tmp_path)
    env["HANDOFF_DEP_PROFILE"] = "gpu"
    subprocess.run(["bash", str(project / "scripts/install_cu128.sh")],
                   env=env, check=True, capture_output=True, text=True)
    actual = [json.loads(line) for line in calls.read_text().splitlines()]
    assert any("torch==2.11.0+cu128" in c["args"] for c in actual)
    assert not any("torch==2.14.1+cu130" in c["args"] for c in actual)


def test_installer_stops_at_first_package_failure(tmp_path):
    project, calls, env = setup_fixture(tmp_path)
    env["SETUP_TEST_FAIL"] = "1"
    result = subprocess.run([
        "bash", str(project / "scripts/server_setup.sh"), "config.json", "gpu-cu128",
    ], env=env, capture_output=True, text=True)
    actual = [json.loads(line) for line in calls.read_text().splitlines()]
    assert result.returncode == 9 and "사전 점검 완료" not in result.stdout
    assert sum(c["args"][:3] == ["-m", "pip", "install"] for c in actual) == 1


def test_unsupported_profile_fails_before_any_package_install(tmp_path):
    project, calls, env = setup_fixture(tmp_path)
    result = subprocess.run([
        "bash", str(project / "scripts/server_setup.sh"), "config.json", "unsupported",
    ], env=env, capture_output=True, text=True)
    actual = [json.loads(line) for line in calls.read_text().splitlines()]
    assert result.returncode == 1
    assert not any(c["args"][:3] == ["-m", "pip", "install"] for c in actual)
