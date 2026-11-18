import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys

import pytest


ROOT = Path(__file__).parents[1]


@pytest.mark.parametrize("reuse", [False, True])
def test_suite_preserves_failed_dataset_and_runs_the_other_datasets(tmp_path, reuse):
    project = tmp_path / "project"
    (project / "scripts").mkdir(parents=True)
    (project / "configs").mkdir()
    shutil.copyfile(ROOT / "scripts/run_offline_suite.sh", project / "scripts/run_offline_suite.sh")
    shutil.copyfile(ROOT / "configs/pilot_qwen3_4b_8b_context.json",
                    project / "configs/pilot_qwen3_4b_8b_context.json")
    worker = project / "scripts/run_backendai_smoke_v2.sh"
    worker.write_text(
        '#!/bin/bash\nset -e\nprintf "%s\\n" "$*" >> "$TEST_WORKER_CALLS"\n'
        'test "$3" = all\ntest -f "$2"\n'
        '[[ "$1" != */mmlupro ]] || exit 9\n'
    )
    rebuilt = project / "scripts/run_rebuilt_offline.sh"
    rebuilt.write_text(
        '#!/bin/bash\nset -e\nprintf "RUN %s\\n" "$*" >> "$TEST_ORDER"\n'
        'printf "%s\\n" "$*" >> "$TEST_WORKER_CALLS"\n'
        'test -f "$1/inputs/items.jsonl"\n[[ "$1" != */mmlupro ]] || exit 9\n'
    )
    subprocess.run(["git", "init", "-q", str(project)], check=True)
    subprocess.run(["git", "-C", str(project), "add", "."], check=True)
    subprocess.run(["git", "-C", str(project), "-c", "user.name=fixture",
                    "-c", "user.email=fixture@example.com", "commit", "-qm", "Fixture"], check=True)
    binaries = tmp_path / "bin"
    binaries.mkdir()
    python = binaries / "python"
    python.write_text(
        '#!/bin/bash\nset -e\n'
        'if [[ "$1 $2 $3" = "-m handoff.cli prepare" ]]; then\n'
        '  touch "${@: -1}"\n'
        'fi\n'
        'if [[ "$1 $2 $3" = "-m handoff.cli rebuild-solos" ]]; then\n'
        '  printf "IMPORT %s\\n" "$*" >> "$TEST_ORDER"\n'
        '  mkdir -p "${@: -1}/inputs"\n'
        '  touch "${@: -1}/inputs/items.jsonl"\n'
        'fi\n'
        'exit 0\n'
    )
    python.chmod(0o755)
    for name, text in {
        "nvidia-smi": "#!/bin/sh\nexit 0\n",
        "sleep": "#!/bin/sh\nexec " + shlex.quote(sys.executable)
        + " -c 'import time; time.sleep(0.02)'\n",
    }.items():
        path = binaries / name
        path.write_text(text)
        path.chmod(0o755)
    suite = tmp_path / "suite"
    calls = tmp_path / "calls.log"
    order = tmp_path / "order.log"
    env = {**os.environ, "PATH": str(binaries) + os.pathsep + os.environ["PATH"],
           "TEST_WORKER_CALLS": str(calls), "TEST_ORDER": str(order)}
    args = [str(tmp_path / "old-suite"), str(tmp_path / "old-code")] if reuse else []
    result = subprocess.run(["bash", str(project / "scripts/run_offline_suite.sh"),
                             str(suite), str(tmp_path / "gpu.lock"), *args],
                            env=env, capture_output=True, text=True, timeout=10)
    assert result.returncode == 1, result.stderr
    entries = [line.split("\t") for line in (suite / "results.tsv").read_text().splitlines()[1:]]
    assert [(r[0], r[1], r[2], r[3]) for r in entries] == [
        ("mmlupro", "70", "980", "9"), ("aime2025", "30", "420", "0"),
        ("zebralogic", "678", "9492", "0"),
    ]
    invoked = [shlex.split(line) for line in calls.read_text().splitlines()]
    if reuse:
        assert [Path(args[0]).name for args in invoked] == ["mmlupro", "aime2025", "zebralogic"]
        assert [line.split()[0] for line in order.read_text().splitlines()] == [
            "IMPORT", "IMPORT", "IMPORT", "RUN", "RUN", "RUN",
        ]
    else:
        assert [args[3] for args in invoked] == ["70", "30", "678"]
        assert all(args[4] == str(project / "configs/pilot_qwen3_4b_8b_context.json") for args in invoked)
    assert (suite / "suite_status.json").read_text().strip() == '{"exit_code": 1}'
