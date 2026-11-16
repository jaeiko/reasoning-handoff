import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).parents[1]


def fake_installer(tmp_path):
    project = tmp_path / "project"
    (project / "scripts").mkdir(parents=True)
    shutil.copyfile(ROOT / "scripts/install_cu128.sh", project / "scripts/install_cu128.sh")
    binaries = project / ".venv-cu128/bin"
    binaries.mkdir(parents=True)
    python = binaries / "python"
    # This fixture checks shell orchestration; it does not download a CUDA wheel.
    python.write_text(
        "#!" + sys.executable + "\n"
        "import json, os, sys\n"
        'with open(os.environ["INSTALL_TEST_CALLS"], "a") as f:\n'
        '    f.write(json.dumps({"args": sys.argv[1:], '
        '"constraint": os.environ.get("PIP_CONSTRAINT"), '
        '"build_constraint": os.environ.get("PIP_BUILD_CONSTRAINT"), '
        '"cert": os.environ.get("PIP_CERT")}) + "\\n")\n'
        'if os.environ.get("INSTALL_TEST_FAIL") == "1":\n'
        "    raise SystemExit(9)\n"
    )
    python.chmod(0o755)
    calls = tmp_path / "calls.jsonl"
    env = dict(
        os.environ,
        INSTALL_TEST_CALLS=str(calls),
        PIP_CONSTRAINT="/vendor/constraints.txt",
        PIP_BUILD_CONSTRAINT="/vendor/build.txt",
        PIP_CERT="/existing/trust.pem",
    )
    return project, calls, env


def test_installer_scopes_constraint_overrides_and_preserves_trust_configuration(tmp_path):
    project, calls, env = fake_installer(tmp_path)
    subprocess.run(
        ["bash", str(project / "scripts/install_cu128.sh")],
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )
    actual = [json.loads(line) for line in calls.read_text().splitlines()]
    assert len(actual) == 4
    assert all(c["constraint"] == c["build_constraint"] == "/dev/null" for c in actual)
    assert all(c["cert"] == "/existing/trust.pem" for c in actual)
    assert actual[0]["args"] == [
        "-m",
        "pip",
        "install",
        "torch==2.11.0+cu128",
        "--index-url",
        "https://download.pytorch.org/whl/cu128",
    ]
    assert actual[1]["args"] == ["-m", "pip", "install", "-e", ".[gpu-cu128,dev]"]
    assert actual[2]["args"] == ["-m", "pip", "check"]
    assert actual[3]["args"] == ["-m", "pytest", "-q", "-ra"]
    assert env["PIP_CONSTRAINT"] == "/vendor/constraints.txt"
    logs = list((project / "runs/environment").glob("install-cu128-*.log"))
    assert len(logs) == 1 and "Install checks passed" in logs[0].read_text()


def test_installer_stops_on_first_failure_and_does_not_claim_success(tmp_path):
    project, calls, env = fake_installer(tmp_path)
    env["INSTALL_TEST_FAIL"] = "1"
    result = subprocess.run(
        ["bash", str(project / "scripts/install_cu128.sh")], env=env, capture_output=True, text=True
    )
    assert result.returncode == 9
    assert len(calls.read_text().splitlines()) == 1
    assert "Install checks passed" not in result.stdout
