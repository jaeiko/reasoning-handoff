import importlib.util
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import time

import pytest


ROOT = Path(__file__).parents[1]
spec = importlib.util.spec_from_file_location("wait_for_run", ROOT / "scripts/wait_for_run.py")
wait_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(wait_module)


def test_waiter_waits_for_the_identified_run_without_terminating_it():
    process = subprocess.Popen([
        sys.executable, "-c", "import time; time.sleep(0.2)", "handoff.cli", "run",
    ])
    wait_module.wait_for_run(process.pid)
    assert process.wait(timeout=2) == 0


def test_waiter_rejects_an_unrelated_live_process():
    process = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    try:
        with pytest.raises(ValueError, match="실험 프로세스"):
            wait_module.wait_for_run(process.pid)
        assert process.poll() is None
    finally:
        process.terminate()
        process.wait(timeout=2)


def test_waiter_accepts_a_run_that_already_exited():
    process = subprocess.Popen([sys.executable, "-c", "pass"])
    process.wait(timeout=2)
    wait_module.wait_for_run(process.pid)


def test_portable_waiter_checks_process_identity_without_proc():
    process = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    try:
        with pytest.raises(ValueError, match="실험 프로세스"):
            wait_module._wait_portable(process.pid)
        assert process.poll() is None
    finally:
        process.terminate()
        process.wait(timeout=2)


def test_portable_waiter_fails_closed_when_ps_identity_is_unknown(monkeypatch):
    monkeypatch.setattr(wait_module.subprocess, "run", lambda *a, **kw:
                        subprocess.CompletedProcess([], 2, stdout="", stderr="unavailable"))
    with pytest.raises(ValueError, match="동일성"):
        wait_module._portable_info(12345)


def test_portable_waiter_rejects_reused_pid(monkeypatch):
    values = iter([("start-one", "python -m handoff.cli run"),
                   ("start-two", "python -m handoff.cli run")])
    monkeypatch.setattr(wait_module, "_portable_info", lambda pid: next(values))
    with pytest.raises(ValueError, match="재사용"):
        wait_module._wait_portable(12345)


def test_portable_waiter_handles_disappearing_argv_during_exit(monkeypatch):
    values = iter([("start-one", "(bash)"), None])
    monkeypatch.setattr(wait_module, "_portable_info", lambda pid: next(values))
    monkeypatch.setattr(wait_module.time, "sleep", lambda _: None)
    wait_module._wait_portable(12345)


@pytest.mark.parametrize("pid", [0, 1, True, -1])
def test_waiter_rejects_invalid_pid(pid):
    with pytest.raises(ValueError):
        wait_module.wait_for_run(pid)


@pytest.mark.parametrize("item_count", [2, 10, 70])
def test_launcher_uses_a_pinned_worktree_and_new_sources_without_changing_active_checkout(
    tmp_path, item_count,
):
    # This fixture tests source isolation and environment routing, not GPU inference.
    repo = tmp_path / "active"
    repo.mkdir()

    def git(*args):
        return subprocess.run(["git", "-C", str(repo), *args], check=True,
                              capture_output=True, text=True).stdout.strip()

    git("init")
    git("config", "user.name", "fixture")
    git("config", "user.email", "fixture@example.invalid")
    (repo / "marker").write_text("old")
    (repo / "scripts").mkdir()
    (repo / "scripts/detect_gpu_profile.sh").write_text("#!/bin/bash\nprintf 'gpu\\n'\n")
    git("add", "marker", "scripts")
    git("commit", "-m", "active experiment version")
    old = git("rev-parse", "HEAD")
    (repo / "marker").write_text("new")
    (repo / "scripts/detect_gpu_profile.sh").write_text(
        (ROOT / "scripts/detect_gpu_profile.sh").read_text()
    )
    (repo / "scripts/run_backendai_smoke_v2.sh").write_text(
        '#!/bin/bash\nmkdir -p "$1"\nprintf "%s\\n%s\\n%s\\n%s\\n%s\\n" '
        '"$PYTHONPATH" "$HANDOFF_WAIT_PID" "$2" "$3" "$4" > "$1/route.txt"\n'
        'python -c "import handoff; print(handoff.__file__)" > "$1/module-path.txt"\n'
        'command -v python > "$1/python-path.txt"\n'
        'touch "$1/ready"\nwhile [ ! -f "$1/release" ]; do sleep 0.02; done\n'
    )
    (repo / "src/handoff").mkdir(parents=True)
    (repo / "src/handoff/__init__.py").write_text('VERSION = "new"\n')
    git("add", "marker", "scripts", "src")
    git("commit", "-m", "controlled experiment version")
    new = git("rev-parse", "HEAD")
    git("update-ref", "refs/remotes/origin/main", new)
    git("checkout", "--detach", old)
    (repo / "data").mkdir()
    old_data = repo / "data/mmlupro_a5000_smoke2.jsonl"
    old_data.write_text('preserve the original two-question evidence\n')
    # A torch-less .venv comes first in the search order and must be skipped.
    torchless = repo / ".venv/bin"
    torchless.mkdir(parents=True)
    (torchless / "python").write_text("#!/bin/sh\nexit 1\n")
    (torchless / "python").chmod(0o755)
    binaries = repo / ".venv-cu128/bin"
    binaries.mkdir(parents=True)
    # CI has no CUDA torch; a stub torch with a CUDA build string passes the launcher's env check.
    stub = tmp_path / "stub-torch"
    (stub / "torch").mkdir(parents=True)
    (stub / "torch/__init__.py").write_text("class version:\n    cuda = '12.8'\n")
    (binaries / "python").write_text(
        "#!/bin/sh\nPYTHONPATH=" + shlex.quote(str(stub)) + '${PYTHONPATH:+:$PYTHONPATH} exec '
        + shlex.quote(sys.executable) + ' "$@"\n'
    )
    (binaries / "python").chmod(0o755)
    smi = binaries / "nvidia-smi"
    smi.write_text("#!/bin/sh\nprintf 'CUDA Version: 13.0\\n'\n")
    smi.chmod(0o755)
    (binaries / "activate").write_text(
        "export PATH=" + shlex.quote(str(binaries)) + ':"$PATH"\n'
    )
    launch_env = dict(os.environ)
    for key in ("VIRTUAL_ENV", "CONDA_PREFIX", "HANDOFF_VENV", "HANDOFF_DEP_PROFILE"):
        launch_env.pop(key, None)
    command = ["bash", str(ROOT / "scripts/launch_qwen3_pilot.sh"), "", new]
    if item_count != 2:
        command.append(str(item_count))
    result = subprocess.run(command, cwd=repo, env=launch_env, check=True,
                            capture_output=True, text=True)
    output = Path(re.search(r"^Results: (.+)$", result.stdout, re.M).group(1))
    deadline = time.monotonic() + 5
    while not (output / "ready").exists() and time.monotonic() < deadline:
        time.sleep(0.02)
    try:
        route = (output / "route.txt").read_text().splitlines()
        checkout = tmp_path / ("reasoning-handoff-qwen3-" + new[:12])
        assert git("rev-parse", "HEAD") == old and (repo / "marker").read_text() == "old"
        assert (checkout / "marker").read_text() == "new"
        launch_log = output.with_name(output.name + ".launch.log")
        assert launch_log.read_text().splitlines()[:2] == [f"Commit: {new}", f"Code: {checkout}"]
        assert route[0].split(os.pathsep)[0] == str(checkout / "src")
        assert route[3] == "all"
        assert route[4] == str(item_count)
        assert route[2] == (str(old_data) if item_count == 2 else "-")
        assert old_data.read_text() == 'preserve the original two-question evidence\n'
        assert (f"_pilot{item_count}_" in output.name) == (item_count != 2)
        assert (output / "python-path.txt").read_text().strip() == str(binaries / "python")
        assert (output / "module-path.txt").read_text().strip() == str(
            checkout / "src/handoff/__init__.py"
        )
        repeat = subprocess.run([
            "bash", str(ROOT / "scripts/launch_qwen3_pilot.sh"), "", new,
        ], cwd=repo, env=launch_env, capture_output=True, text=True)
        assert repeat.returncode == 2 and "already queued or running" in repeat.stderr
    finally:
        (output / "release").touch()
        wait_module.wait_for_run(int(re.search(r"^PID: (\d+)", result.stdout, re.M).group(1)))
