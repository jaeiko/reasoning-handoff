import importlib.util
import json
import os
from pathlib import Path
import subprocess

from handoff.core import atomic_json


ROOT = Path(__file__).parents[1]
SPEC = importlib.util.spec_from_file_location("offline_health", ROOT / "scripts/watch_offline_health.py")
health = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(health)


def fixture(tmp_path, monkeypatch):
    code, suite = tmp_path / "code", tmp_path / "suite"
    (code / "src/handoff").mkdir(parents=True)
    (code / "src/handoff/core.py").write_text("# pinned experiment fixture\n")
    config = json.loads((ROOT / "configs/pilot_qwen3_4b_8b_context.json").read_text())
    atomic_json(code / "configs/pilot_qwen3_4b_8b_context.json", config)
    subprocess.run(["git", "init", "-q", str(code)], check=True)
    subprocess.run(["git", "-C", str(code), "add", "."], check=True)
    subprocess.run(["git", "-C", str(code), "-c", "user.name=fixture",
                    "-c", "user.email=fixture@example.com", "commit", "-qm", "Fixture"], check=True)
    suite.mkdir()
    (suite / "code_commit.txt").write_bytes(
        subprocess.check_output(["git", "-C", str(code), "rev-parse", "HEAD"])
    )
    run = suite / "mmlupro"
    atomic_json(run / "manifest.json", {
        "config": config, "code_digest": health.digest({"core.py": "# pinned experiment fixture\n"}),
        "data_digest": "fixture", "item_ids": ["i1", "i2"], "synthetic": False,
        "models": {key: {"repo": pin[0], "revision": pin[1]} for key, pin in health.MODELS.items()},
        "runtime": {"pytorch_alloc_conf": "expandable_segments:True"},
    })
    atomic_json(run / "plan.json", {"cases": {str(i): {} for i in range(28)}})
    atomic_json(run / "data_snapshot.json", {})
    atomic_json(suite / "mmlupro.monitor-audit.json", {"integrity_ok": True, "actual_records": 0})
    binaries = tmp_path / "bin"
    binaries.mkdir()
    executable = binaries / "nvidia-smi"
    executable.write_text("#!/bin/sh\nexit 0\n")
    executable.chmod(0o755)
    monkeypatch.setenv("PATH", str(binaries) + os.pathsep + os.environ["PATH"])
    return suite, run, health.Observer(suite, code, {"mmlupro": (2, "fixture")})


def record(condition, trace="complete", finish="answer_closed", status="completed"):
    return {
        "key": [condition, trace], "condition": condition, "receiver": "qwen3_4b",
        "status": status, "receiver_thinking": condition == "solo_on",
        "trace": {"status": trace}, "source_full_generation_seconds": 4,
        "evaluation": {"correct": False, "output_contract_valid": finish != "length",
                       "repetition_detected": finish == "length"},
        "generation": {} if status != "completed" else {
            "finish_reason": finish, "input_tokens": 20, "output_tokens": 10,
            "generation_seconds": 2, "token_budget": {
                "effective_new_tokens": 100, "context_limit": 120,
            },
        },
    }


def test_counts_sample_failures_without_hiding_them_or_modifying_evidence(tmp_path, monkeypatch):
    suite, run, observer = fixture(tmp_path, monkeypatch)
    for name, row in {
        "empty": record("solo_on", "empty"),
        "limit": record("solo_on", "unclosed", "length"),
        "invalid": record("handoff", status="invalid_source"),
        "valid": record("handoff"),
    }.items():
        atomic_json(run / "records" / (name + ".json"), row)
    before = {p: p.read_bytes() for p in suite.rglob("*.json")}
    first = observer.inspect()
    counts = first["datasets"]["mmlupro"]
    assert not first["alerts"]
    assert first["sample_failures_present"] is True
    assert counts["empty_source_count"] == 1 and counts["unfinished_source_count"] == 2
    assert counts["failure_counts"]["length"] == 1
    assert counts["failure_counts"]["invalid_source"] == 1
    assert counts["repetition_and_length_count"] == 1
    assert counts["saved_records"] == 4 and counts["expected_records"] == 28
    assert before == {p: p.read_bytes() for p in before}
    atomic_json(run / "records/empty.json", record("solo_on"))
    assert observer.inspect()["datasets"]["mmlupro"]["empty_source_count"] == 0


def test_flags_memory_error_and_broken_evidence(tmp_path, monkeypatch):
    suite, run, observer = fixture(tmp_path, monkeypatch)
    (suite / "mmlupro.launch.log").write_text("torch.cuda.OutOfMemoryError: out of memory\n")
    (run / "records").mkdir()
    (run / "records/broken.json").write_text("{bad JSON")
    result = observer.inspect()
    assert "mmlupro:runtime_error" in result["alerts"]
    assert "mmlupro:evidence_or_runtime_error" in result["alerts"]
    assert result["datasets"]["mmlupro"]["malformed_records"]
    (observer.code / "src/handoff/core.py").write_text("# changed\n")
    assert "mmlupro:code_matches" in observer.inspect()["alerts"]


def test_prepare_failure_is_detected_before_manifest_exists(tmp_path, monkeypatch):
    suite, run, observer = fixture(tmp_path, monkeypatch)
    (run / "manifest.json").unlink()
    (suite / "results.tsv").write_text("dataset\texit_code\nmmlupro\t9\n")
    result = observer.inspect()
    assert result["datasets"]["mmlupro"]["state"] == "failed"
    assert "mmlupro:nonzero_exit" in result["alerts"]


def test_receiver_mode_and_missing_full_provider_cost_raise_alerts(tmp_path, monkeypatch):
    _, run, observer = fixture(tmp_path, monkeypatch)
    row = record("handoff")
    row["receiver_thinking"] = True
    row["source_full_generation_seconds"] = None
    atomic_json(run / "records/handoff.json", row)
    result = observer.inspect()
    assert "mmlupro:thinking_error" in result["alerts"]
    assert "mmlupro:missing_provider_time" in result["alerts"]


def test_prefix_overruns_are_detected_independently_of_old_integrity_audit(tmp_path, monkeypatch):
    _, run, observer = fixture(tmp_path, monkeypatch)
    source = record("solo_on")
    source["trace"]["ids"] = list(range(8))
    source["cuts"] = {"0.25": {"token_ids": list(range(8)), "tokens": 2}}
    receiver = record("handoff")
    receiver.update(ratio=0.25, prefix={"token_ids": list(range(8)), "full_tokens": 8})
    atomic_json(run / "records/source.json", source)
    atomic_json(run / "records/receiver.json", receiver)
    result = observer.inspect()
    dataset = result["datasets"]["mmlupro"]
    assert dataset["partial_audit_integrity_ok"] is True
    assert dataset["partial_audit_prefix_budget_ok"] is None
    assert dataset["failure_counts"]["budget_error"] == 0
    assert dataset["failure_counts"]["prefix_budget_error"] == 2
    assert "mmlupro:prefix_budget_error" in result["alerts"]


def test_prepared_cached_solos_do_not_make_a_queued_dataset_look_running(tmp_path, monkeypatch):
    suite, run, observer = fixture(tmp_path, monkeypatch)
    (suite / "current_dataset.txt").write_text("aime2025")
    atomic_json(run / "records/source.json", record("solo_on"))
    result = observer.inspect()
    assert result["datasets"]["mmlupro"]["saved_records"] == 1
    assert result["datasets"]["mmlupro"]["state"] == "queued"


def test_failed_suite_setup_raises_an_alert(tmp_path, monkeypatch):
    suite, _, observer = fixture(tmp_path, monkeypatch)
    atomic_json(suite / "suite_status.json", {"exit_code": 2})
    assert "suite_nonzero_exit" in observer.inspect()["alerts"]
