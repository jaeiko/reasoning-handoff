#!/usr/bin/env python3
"""Observe an existing offline suite without importing models or changing evidence."""

import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import tempfile
import time


DATASETS = {
    "mmlupro": (70, "fd1fda5e4b2981838d64bf57de655fa0930389103b0923bdca9555ee2001e22a"),
    "aime2025": (30, "6ac2c533e1ef12eb7d195db63c86b82a3196ebcdb0c20a575250eb8d21aac85e"),
    "zebralogic": (678, "a985fb6bc6e93fdb26e3535bf6c5e4f968dd60236427eb6ca312f17b7d0bad25"),
}
MODELS = {
    "qwen3_4b": ("Qwen/Qwen3-4B", "1cfa9a7208912126459214e8b04321603b3df60c"),
    "qwen3_8b": ("Qwen/Qwen3-8B", "b968826d9c46dd6066d109eabc6255188de91218"),
}
ERROR_PATTERN = re.compile(
    r"Traceback|OutOfMemoryError|CUDA error|CUDA driver initialization error|out of memory",
    re.I,
)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def publish(path, value):
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                         prefix=".health-", delete=False) as handle:
            temporary = Path(handle.name)
            json.dump(value, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def prefix_budget_error(row):
    """Check stored original-token caps even for legacy runs and old audit files."""
    if row["status"] != "completed":
        return False
    if row["condition"] == "solo_on":
        ids = (row.get("trace") or {}).get("ids")
        if not isinstance(ids, list) or not ids:
            return False
        cuts = ((float(ratio), cut, len(ids)) for ratio, cut in row.get("cuts", {}).items()
                if "error" not in cut)
    elif row["condition"] in ("handoff", "self") and row.get("prefix"):
        cuts = [(row["ratio"], row["prefix"], row["prefix"]["full_tokens"])]
    else:
        return False
    return any(len(cut["token_ids"]) > math.floor(full * ratio) for ratio, cut, full in cuts)


def record_summary(row):
    gen, evaluation = row.get("generation", {}), row["evaluation"]
    on = row["condition"] == "solo_on"
    budget = gen.get("token_budget", {})
    return {
        "key": row["key"], "condition": row["condition"], "receiver": row["receiver"],
        "trace": (row.get("trace") or {}).get("status") if on else None,
        "invalid_source": row["status"] == "invalid_source",
        "length": gen.get("finish_reason") == "length",
        "format_failure": row["status"] == "completed"
        and evaluation.get("output_contract_valid") is not True,
        "repetition": evaluation.get("repetition_detected") is True,
        "output_tokens": gen.get("output_tokens", 0),
        "budget_error": bool(gen) and (
            type(budget.get("effective_new_tokens")) is not int
            or type(budget.get("context_limit")) is not int
            or gen["input_tokens"] + budget["effective_new_tokens"] > budget["context_limit"]
        ),
        "prefix_budget_error": prefix_budget_error(row),
        "thinking_error": row["status"] == "completed" and row["receiver_thinking"] is not on,
        "missing_generation_time": bool(gen) and gen.get("generation_seconds") is None,
        "missing_provider_time": row["status"] == "completed"
        and row["condition"] in ("handoff", "self")
        and row.get("source_full_generation_seconds") is None,
    }


def process_start(pid, suite):
    try:
        command = Path(f"/proc/{pid}/cmdline").read_bytes()
        fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[-1].split()
        if str(suite).encode() in command and b"run_offline_suite.sh" in command:
            return fields[19] if fields[0] not in {"Z", "X"} else None
    except (OSError, IndexError):
        pass
    return None


class Observer:
    def __init__(self, suite, code, datasets=None, suite_pid=None):
        self.suite, self.code = Path(suite).resolve(), Path(code).resolve()
        self.datasets = DATASETS if datasets is None else datasets
        self.cache = {}
        self.suite_pid = suite_pid
        self.suite_start = process_start(suite_pid, self.suite) if suite_pid else None

    def inspect(self):
        suite, code = self.suite, self.code
        expected_config = read(code / "configs/pilot_qwen3_4b_8b_context.json")
        expected_code = digest({p.name: p.read_text(encoding="utf-8")
                                for p in sorted((code / "src/handoff").glob("*.py"))})
        expected_commit = (suite / "code_commit.txt").read_text().strip()
        current_commit = subprocess.check_output(
            ["git", "-C", str(code), "rev-parse", "HEAD"], text=True, timeout=10,
        ).strip()
        alerts = [] if current_commit == expected_commit else ["experiment_commit_changed"]
        finished = {}
        if (suite / "results.tsv").exists():
            with (suite / "results.tsv").open() as handle:
                for row in csv.DictReader(handle, delimiter="\t"):
                    try:
                        finished[row["dataset"]] = int(row["exit_code"])
                    except (TypeError, ValueError):
                        pass  # The launcher may still be appending the final line.
        reports = {}
        for name, (count, data_digest) in self.datasets.items():
            run = suite / name
            runtime_errors = []
            for path in (suite / (name + ".launch.log"), suite / (name + ".prepare.log")):
                if path.exists():
                    runtime_errors.extend(line[:240] for line in
                                          path.read_text(errors="replace").splitlines()
                                          if ERROR_PATTERN.search(line))
            if runtime_errors:
                alerts.append(name + ":runtime_error")
            if name in finished and finished[name] != 0:
                alerts.append(name + ":nonzero_exit")
            required = [run / f for f in ("manifest.json", "plan.json", "data_snapshot.json")]
            if not all(p.is_file() for p in required):
                reports[name] = {
                    "state": "failed" if name in finished or runtime_errors
                    else "preparing" if run.exists() else "queued",
                    "exit_code": finished.get(name), "runtime_errors": runtime_errors[:8],
                }
                continue
            manifest, plan = read(required[0]), read(required[1])
            checks = {
                "config_matches": manifest["config"] == expected_config,
                "code_matches": manifest["code_digest"] == expected_code,
                "data_matches": manifest["data_digest"] == data_digest,
                "item_count_matches": len(manifest["item_ids"]) == count,
                "plan_count_matches": len(plan["cases"]) == count * 14,
                "real_model_run": manifest["synthetic"] is False,
                "models_pinned": all(
                    (manifest["models"].get(key, {}).get("repo"),
                     manifest["models"].get(key, {}).get("revision")) == pin
                    for key, pin in MODELS.items()
                ),
                "allocator_matches": manifest["runtime"].get("pytorch_alloc_conf")
                == "expandable_segments:True",
            }
            alerts.extend(name + ":" + k for k, value in checks.items() if not value)
            summaries, malformed = [], []
            for path in (run / "records").glob("*.json"):
                stat = path.stat()
                signature = (stat.st_mtime_ns, stat.st_size)
                try:
                    if path not in self.cache or self.cache[path][0] != signature:
                        self.cache[path] = signature, record_summary(read(path))
                    summaries.append(self.cache[path][1])
                except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
                    malformed.append({"file": path.name, "error": str(error)})
            failures = {}
            for key in ("length", "invalid_source", "format_failure", "budget_error",
                        "prefix_budget_error",
                        "thinking_error", "missing_generation_time", "missing_provider_time"):
                failures[key] = [row["key"] for row in summaries if row[key]]
            trace_counts = Counter(row["trace"] for row in summaries if row["condition"] == "solo_on")
            empty = [row["key"] for row in summaries if row["trace"] == "empty"]
            unfinished = [row["key"] for row in summaries
                          if row["condition"] == "solo_on" and row["trace"] != "complete"]
            audit_path = suite / (name + ".monitor-audit.json")
            audit = read(audit_path) if audit_path.exists() else {}
            for key in ("budget_error", "prefix_budget_error", "thinking_error", "missing_generation_time",
                        "missing_provider_time"):
                if failures[key]:
                    alerts.append(name + ":" + key)
            if malformed or runtime_errors or audit.get("integrity_ok") is False:
                alerts.append(name + ":evidence_or_runtime_error")
            if audit.get("prefix_budget_ok") is False and not failures["prefix_budget_error"]:
                alerts.append(name + ":prefix_budget_error")
            status = read(run / "run_status.json") if (run / "run_status.json").exists() else {}
            progress_path = suite / (name + ".progress.json")
            progress = read(progress_path) if progress_path.exists() else {}
            current = suite / "current_dataset.txt"
            fallback_state = "queued" if current.exists() and current.read_text().strip() != name else "running"
            reports[name] = {
                "state": progress.get("state", fallback_state), "saved_records": len(summaries),
                "expected_records": count * 14, "checks": checks,
                "by_condition": dict(Counter(row["condition"] for row in summaries)),
                "by_receiver": dict(Counter(row["receiver"] for row in summaries)),
                "trace_status": dict(trace_counts), "empty_source_count": len(empty),
                "unfinished_source_count": len(unfinished),
                "failure_counts": {key: len(value) for key, value in failures.items()},
                "failure_examples": {key: value[:5] for key, value in failures.items() if value},
                "empty_source_examples": empty[:5],
                "repetition_and_length_count": sum(row["repetition"] and row["length"]
                                                   for row in summaries),
                "max_output_tokens": max((row["output_tokens"] for row in summaries), default=0),
                "malformed_records": malformed[:5], "runtime_errors": runtime_errors[:8],
                "partial_audit_integrity_ok": audit.get("integrity_ok"),
                "partial_audit_prefix_budget_ok": audit.get("prefix_budget_ok"),
                "partial_audit_records": audit.get("actual_records"),
                "partial_audit_age_seconds": round(time.time() - audit_path.stat().st_mtime, 1)
                if audit_path.exists() else None,
                "exit_code": status.get("exit_code"),
            }
            if status and status.get("exit_code") != 0 and name not in finished:
                alerts.append(name + ":nonzero_exit")
        suite_status = read(suite / "suite_status.json") if (suite / "suite_status.json").exists() else {}
        if suite_status and suite_status.get("exit_code") != 0:
            alerts.append("suite_nonzero_exit")
        suite_alive = bool(self.suite_start and self.suite_start ==
                           process_start(self.suite_pid, suite)) if self.suite_pid else None
        if self.suite_pid and not suite_alive and not suite_status:
            alerts.append("suite_launcher_not_alive")
        gpu = subprocess.run(
            ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.total", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=10,
        )
        if gpu.returncode:
            alerts.append("gpu_query_failed")
        return {
            "health_schema_version": 1, "checked_at_utc": datetime.now(timezone.utc).isoformat(),
            "experiment_commit": expected_commit, "observer_pid": os.getpid(),
            "suite_launcher_alive": suite_alive,
            "suite_finished": bool(suite_status), "suite_exit_code": suite_status.get("exit_code"),
            "alerts": alerts, "datasets": reports, "gpu_inventory": gpu.stdout.strip(),
            "sample_failures_present": any(
                report.get("unfinished_source_count", 0)
                or any(report.get("failure_counts", {}).get(key, 0)
                       for key in ("length", "invalid_source", "format_failure"))
                for report in reports.values()
            ),
            "scope": "read_only_operational_checks_not_performance_or_semantic_review",
            "semantic_answer_exposure_review": "required_before_partial_reasoning_conclusions",
            "online_request_latency": "separate_experiment_required",
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", type=Path)
    parser.add_argument("--experiment-code", type=Path, required=True)
    parser.add_argument("--interval", type=float, default=60)
    parser.add_argument("--suite-pid", type=int)
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args()
    if not math.isfinite(args.interval) or args.interval <= 0:
        parser.error("interval must be positive and finite")
    observer = Observer(args.suite, args.experiment_code, suite_pid=args.suite_pid)
    while True:
        try:
            result = observer.inspect()
        except (OSError, ValueError, KeyError, TypeError, AttributeError,
                subprocess.SubprocessError) as error:
            try:
                final = read(observer.suite / "suite_status.json")
            except (OSError, ValueError):
                final = {}
            result = {
                "health_schema_version": 1,
                "checked_at_utc": datetime.now(timezone.utc).isoformat(),
                "observer_pid": os.getpid(), "alerts": ["observer_error"],
                "error": str(error), "suite_finished": bool(final),
                "suite_exit_code": final.get("exit_code"),
            }
        publish(observer.suite / "health.json", result)
        print(json.dumps(result, ensure_ascii=False), flush=True)
        if args.once or result["suite_finished"]:
            return int(bool(result["alerts"]) or result["suite_exit_code"] not in (None, 0))
        time.sleep(args.interval)


if __name__ == "__main__":
    raise SystemExit(main())
