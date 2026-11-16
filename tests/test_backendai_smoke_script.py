import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import zipfile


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
    before = hashlib.sha256(archive.read_bytes()).digest()
    repeat = subprocess.run(command, env=env, capture_output=True, text=True)
    assert repeat.returncode == 2
    assert hashlib.sha256(archive.read_bytes()).digest() == before
