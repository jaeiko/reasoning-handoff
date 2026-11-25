"""Fresh full-length prompt comparison, corrected offline runs, then real online timing."""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import random
import shutil
import signal
import statistics
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from .audit import audit_run
from .core import atomic_json, digest, read_json
from .data import load_items
from .plan import planned_cases, solo_conditions
from .readiness import check_solo
from .report import export_review, paired_comparison, summarize
from .runner import (
    Store, case_seed, code_hash, initialize_model, locked, offline_handoffs,
    record_solo, run, validate_config,
)

COUNTS = {"mmlupro": 70, "aime2025": 30, "zebralogic": 678}


def now():
    return datetime.now(timezone.utc).isoformat()


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def revision():
    root = Path(__file__).resolve().parents[2]
    return subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()


def partition_puzzles(items):
    groups = {}
    for item in items:
        key = item.get("puzzle_group_id")
        if not key:
            raise ValueError("ZebraLogic의 원래 퍼즐 묶음 식별값이 없습니다")
        groups.setdefault(key, []).append(item)
    shards = [[], []]
    for key in sorted(groups, key=lambda k: (-len(groups[k]), digest(k))):
        shards[min(range(2), key=lambda i: (len(shards[i]), i))].extend(groups[key])
    if not all(shards):
        raise ValueError("두 계산 묶음 모두에 퍼즐이 필요합니다")
    return shards


def prepare_suite(inputs, config_path, output, *, counts=None, session_name=None):
    inputs, output = Path(inputs).resolve(), Path(output).resolve()
    counts = COUNTS if counts is None else counts
    config = validate_config(read_json(config_path))
    if config.get("prompt_version") != 3 or config["models"] != ["qwen3_4b", "qwen3_8b"]:
        raise ValueError("이 검증은 명시적인 Qwen3-4B/8B 지시문 버전 3 설정만 사용합니다")
    loaded, metadata = {}, {}
    for name, count in counts.items():
        loaded[name] = load_items(inputs / (name + ".jsonl"))
        metadata[name] = read_json(inputs / (name + ".jsonl.meta.json"))
        if (len(loaded[name]) != count or any(i["dataset"] != name for i in loaded[name])
                or metadata[name].get("content_sha256") != digest(loaded[name])):
            raise ValueError("고정한 문항과 데이터 manifest가 다릅니다: " + name)
    if set(counts) != set(COUNTS):
        raise ValueError("세 데이터셋의 입력이 모두 필요합니다")
    shards = partition_puzzles(loaded["zebralogic"])
    output.mkdir(parents=True, exist_ok=False)
    (output / "inputs").mkdir()
    (output / "configs").mkdir()
    for name in counts:
        for suffix in (".jsonl", ".jsonl.meta.json"):
            shutil.copy2(inputs / (name + suffix), output / "inputs" / (name + suffix))
    for index, shard in enumerate(shards):
        path = output / "inputs" / f"zebralogic-{index}.jsonl"
        path.write_text("".join(json.dumps(i, ensure_ascii=False) + "\n" for i in shard))
        meta = {**metadata["zebralogic"], "count": len(shard),
                "ids": [i["id"] for i in shard], "content_sha256": digest(shard),
                "parent_content_sha256": digest(loaded["zebralogic"]),
                "compute_shard": {"index": index, "count": 2, "group_key": "puzzle_group_id",
                                  "new_evaluation_partition": False}}
        atomic_json(str(path) + ".meta.json", meta)
    tasks = {}
    for name, device in (("mmlupro", "cuda:0"), ("aime2025", "cuda:1"),
                         ("zebralogic-0", "cuda:0"), ("zebralogic-1", "cuda:1")):
        cfg = copy.deepcopy(config)
        cfg["devices"] = dict.fromkeys(cfg["models"], device)
        atomic_json(output / "configs" / (name + "-v3.json"), cfg)
        tasks[name] = {"input": "inputs/" + name + ".jsonl", "config": "configs/" + name + "-v3.json",
                       "primary": name + "/v3", "count": len(shards[int(name[-1])])
                       if name.startswith("zebralogic-") else counts[name]}
        if not name.startswith("zebralogic-"):
            cfg["prompt_version"] = 2
            atomic_json(output / "configs" / (name + "-v2.json"), cfg)
            tasks[name].update(control=name + "/v2", control_config="configs/" + name + "-v2.json")
    online = copy.deepcopy(config)
    online["devices"] = {"qwen3_4b": "cuda:0", "qwen3_8b": "cuda:1"}
    atomic_json(output / "configs/online-v3.json", online)
    files = {str(p.relative_to(output)): sha256(p) for folder in ("inputs", "configs")
             for p in sorted((output / folder).iterdir()) if p.is_file()}
    plan = {"schema_version": 1, "created_at_utc": now(), "code_digest": code_hash(),
            "code_revision": revision(), "session_name": session_name,
            "counts": counts, "tasks": tasks, "files": files,
            "phases": [["mmlupro", "aime2025"], ["zebralogic-0", "zebralogic-1"],
                       ["online-mmlupro", "online-aime2025"]],
            "all_generations_fresh": True, "source_failures_retained": True,
            "no_automatic_retry_or_favorable_outcome_gate": True,
            "scope": "pilot_inputs_full_length_not_held_out_evaluation",
            "timing": "paired_prompts_same_gpu; online_two_models_resident_on_two_gpus"}
    plan["fingerprint"] = digest(plan)
    atomic_json(output / "protocol.json", plan)
    return plan


def verify_protocol(directory):
    directory = Path(directory)
    plan = read_json(directory / "protocol.json")
    original = plan.pop("fingerprint")
    if digest(plan) != original or plan["code_digest"] != code_hash() or plan["code_revision"] != revision():
        raise ValueError("고정한 실행 계획·코드와 현재 코드가 다릅니다")
    plan["fingerprint"] = original
    if plan.get("session_name") and os.environ.get("BACKENDAI_SESSION_NAME") != plan["session_name"]:
        raise ValueError("지정한 새 GPU 세션이 아닙니다")
    for name, expected in plan["files"].items():
        if sha256(directory / name) != expected:
            raise ValueError("고정한 입력 또는 설정이 변경됐습니다: " + name)
    return plan


def paired_solos(config_v2, config_v3, data_path, control, primary, backend="transformers"):
    v2, v3 = validate_config(read_json(config_v2)), validate_config(read_json(config_v3))
    if v2.get("prompt_version") != 2 or v3 != {**v2, "prompt_version": 3}:
        raise ValueError("짝지은 실험은 지시문 버전만 달라야 합니다")
    items = load_items(data_path)
    if backend == "mock" and any(i["dataset"] != "synthetic" for i in items):
        raise ValueError("모의 실행은 합성 fixture만 허용합니다")
    metadata = read_json(str(data_path) + ".meta.json")
    if metadata.get("content_sha256") != digest(items):
        raise ValueError("문항과 데이터 manifest가 다릅니다")
    with locked(control), locked(primary):
        stores = {2: Store(control, v2, items, backend, metadata),
                  3: Store(primary, v3, items, backend, metadata)}
        if any(list((s.path / "records").glob("*.json")) for s in stores.values()):
            raise ValueError("전체 새 생성 검증에서 기존 결과를 가져오거나 덮어쓸 수 없습니다")
        solo_plan = {k: v for k, v in planned_cases(v2, items).items()
                     if v["condition"] in solo_conditions(v2)}
        atomic_json(Path(control) / "plan.json", {"fingerprint": stores[2].fingerprint, "cases": solo_plan})
        stores[3].register_plan()
        # Previously failing questions lead the fixed full cohort; none are removed.
        ordered = sorted(items, key=lambda i: (i["id"] not in (
            "mmlupro/validation/30", "aime2025/test/20"), items.index(i)))
        for key in reversed(v3["models"]):
            model = initialize_model(stores[3], key)
            atomic_json(Path(control) / "environment" / (key + ".json"), model.metadata)
            try:
                for item in ordered:
                    for seed in v3["seeds"]:
                        jobs = [(version, kind) for version in (2, 3) for kind in solo_conditions(v3)]
                        random.Random(case_seed(seed, item["id"], key + ":paired_prompt_order")).shuffle(jobs)
                        for version, kind in jobs:
                            record_solo(stores[version], model, key, item, seed, kind == "solo_on",
                                        nothinking=kind == "solo_nothinking")
            finally:
                model.close()
        if not audit_run(control)["ok"]:
            raise ValueError("기존 지시문 기준선의 원문 검수가 실패했습니다")
        summarize(control, allow_synthetic=backend == "mock")
        if not check_solo(primary)["ready_for_handoff"]:
            raise ValueError("새 지시문 단독 생성의 기록 검수가 실패했습니다")
        offline_handoffs(stores[3])
        if not audit_run(primary)["ok"]:
            raise ValueError("새 지시문 이식 결과의 원문 검수가 실패했습니다")
        summarize(primary, allow_synthetic=backend == "mock")


def finish_run(path, backend):
    result = audit_run(path)
    if not result["ok"]:
        raise ValueError("실행 원문 검수 실패: " + str(path))
    summarize(path, allow_synthetic=backend == "mock")
    if not (Path(path) / "trace_review.csv").exists():
        export_review(path)
    atomic_json(Path(path) / "run_status.json", {"exit_code": 0, "finished_at_utc": now()})


def worker(directory, task_name, backend="transformers"):
    directory = Path(directory).resolve()
    plan = verify_protocol(directory)
    try:
        if task_name.startswith("online-"):
            dataset = task_name.removeprefix("online-")
            path = directory / task_name
            run(directory / "configs/online-v3.json", directory / "inputs" / (dataset + ".jsonl"),
                path, backend, "online", both_directions=True)
            finish_run(path, backend)
        else:
            task = plan["tasks"][task_name]
            primary = directory / task["primary"]
            if "control" in task:
                paired_solos(directory / task["control_config"], directory / task["config"],
                             directory / task["input"], directory / task["control"], primary, backend)
                finish_run(directory / task["control"], backend)
            else:
                run(directory / task["config"], directory / task["input"], primary, backend, "all")
            finish_run(primary, backend)
        atomic_json(directory / (task_name + ".worker-status.json"),
                    {"status": "complete", "finished_at_utc": now()})
    except BaseException as error:
        atomic_json(directory / (task_name + ".worker-status.json"),
                    {"status": "failed", "finished_at_utc": now(), "error_type": type(error).__name__,
                     "error": str(error), "partial_records_preserved": True})
        raise


def run_counts(directory, plan):
    paths = [t["primary"] for t in plan["tasks"].values()]
    paths += [t["control"] for t in plan["tasks"].values() if "control" in t]
    paths += ["online-mmlupro", "online-aime2025"]
    return {name: len(list((Path(directory) / name / "records").glob("*.json"))) for name in paths}


def run_suite(directory):
    directory = Path(directory).resolve()
    plan = verify_protocol(directory)
    with locked(directory):
        if (directory / "execution.json").exists():
            raise ValueError("기존 전체 검증을 조용히 재시작하지 않습니다")
        inventory = subprocess.check_output([
            "nvidia-smi", "--query-gpu=uuid,name", "--format=csv,noheader"], text=True).splitlines()
        if (len(inventory) != 2 or len(set(inventory)) != 2
                or any("RTX A5000" not in line for line in inventory)):
            raise ValueError("이 고정 비교는 서로 다른 RTX A5000 두 장이 필요합니다")
        apps = subprocess.check_output([
            "nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"], text=True).strip()
        if apps:
            raise ValueError("다른 GPU 실행이 남아 있습니다. 새 검증을 시작하지 않습니다")
        atomic_json(directory / "execution.json", {"started_at_utc": now(), "gpu_inventory": inventory,
                    "protocol_fingerprint": plan["fingerprint"], "code_digest": code_hash(),
                    "code_revision": revision(), "controller_pid": os.getpid()})
        children = []
        handles = []
        def interrupted(signum, frame):
            raise InterruptedError("전체 검증 종료 요청: " + str(signum))
        previous_handler = signal.signal(signal.SIGTERM, interrupted)
        try:
            from .preflight import preflight
            pre = preflight(directory / "configs/online-v3.json", "qwen3_4b", "qwen3_8b",
                            "gpu-cu128", verify_residency=True)
            atomic_json(directory / "two_gpu_preflight.json", pre)
            if not pre["ready"]:
                raise ValueError("두 모델 상주·환경 검증이 실패했습니다")
            for index, phase in enumerate(plan["phases"]):
                # Online directions share both resident devices and run sequentially.
                batches = [[name] for name in phase] if index == 2 else [phase]
                for batch in batches:
                    children = []
                    for name in batch:
                        handle = (directory / (name + ".console.log")).open("x")
                        handles.append(handle)
                        proc = subprocess.Popen([sys.executable, "-m", "handoff.full_validation", "worker",
                                                 str(directory), name], stdout=handle, stderr=subprocess.STDOUT)
                        children.append((name, proc))
                    last_check = 0
                    while True:
                        codes = {name: proc.poll() for name, proc in children}
                        if any(code not in (None, 0) for code in codes.values()):
                            raise RuntimeError("단계 실행 오류: " + str(codes))
                        if time.monotonic() - last_check > 60 or all(code == 0 for code in codes.values()):
                            atomic_json(directory / "controller_status.json", {"at_utc": now(),
                                        "phase": index + 1, "active_tasks": batch, "exit_codes": codes,
                                        "records": run_counts(directory, plan), "state": "running"})
                            last_check = time.monotonic()
                        if all(code == 0 for code in codes.values()):
                            break
                        time.sleep(1)
            report = compare_full_suite(directory)
            atomic_json(directory / "run_status.json", {"status": "complete", "finished_at_utc": now(),
                        "comparison_ready": report["complete"], "no_automatic_claim_of_research_success": True})
        except BaseException as error:
            for _, proc in children:
                if proc.poll() is None:
                    proc.terminate()
            for _, proc in children:
                try:
                    proc.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    proc.kill()
            atomic_json(directory / "run_status.json", {"status": "failed", "finished_at_utc": now(),
                        "error_type": type(error).__name__, "error": str(error),
                        "partial_records_preserved": True, "records": run_counts(directory, plan)})
            raise
        finally:
            for handle in handles:
                handle.close()
            signal.signal(signal.SIGTERM, previous_handler)


def compare_full_suite(directory):
    directory = Path(directory)
    plan = verify_protocol(directory)
    comparison = []
    complete = True
    for name in ("mmlupro", "aime2025"):
        task = plan["tasks"][name]
        control = read_json(directory / task["control"] / "summary.json")
        primary = read_json(directory / task["primary"] / "summary.json")
        before_rows = [read_json(p) for p in (directory / task["control"] / "records").glob("*.json")]
        after_rows = [read_json(p) for p in (directory / task["primary"] / "records").glob("*.json")]
        old = {(g["condition"], g["receiver"]): g for g in control["groups"]}
        for group in primary["groups"]:
            if group["condition"] not in ("solo_on", "solo_off", "solo_nothinking"):
                continue
            before = old[group["condition"], group["receiver"]]
            selected = [r for r in after_rows if (r["condition"], r["receiver"]) ==
                        (group["condition"], group["receiver"])]
            baselines = {(r["item_id"], r["seed"]): r for r in before_rows
                         if (r["condition"], r["receiver"]) ==
                         (group["condition"], group["receiver"])}
            paired = paired_comparison(selected, baselines, set(read_json(
                directory / task["config"])["seeds"]))
            deltas = {}
            for field in ("input_tokens", "output_tokens", "generation_seconds"):
                values = [r["generation"][field] - baselines[r["item_id"], r["seed"]]["generation"][field]
                          for r in selected if r["generation"].get(field) is not None and
                          baselines[r["item_id"], r["seed"]]["generation"].get(field) is not None]
                deltas[field] = {"mean_v3_minus_v2": statistics.mean(values) if values else None,
                                 "paired_n": len(values)}
            values = [r["solo_request_seconds"] - baselines[r["item_id"], r["seed"]]["solo_request_seconds"]
                      for r in selected if r.get("solo_request_seconds") is not None and
                      baselines[r["item_id"], r["seed"]].get("solo_request_seconds") is not None]
            deltas["request_seconds"] = {"mean_v3_minus_v2": statistics.mean(values) if values else None,
                                        "paired_n": len(values)}
            comparison.append({"dataset": name, "condition": group["condition"], "model": group["receiver"],
                               "v2": before, "v3": group, "accuracy_change_pp":
                               100 * (group["accuracy"] - before["accuracy"]),
                               "paired_accuracy": paired, "paired_cost_and_time": deltas})
        complete &= control["all_planned_records_present"] and primary["all_planned_records_present"]
    summaries = {}
    for name in ("mmlupro/v3", "aime2025/v3", "zebralogic-0/v3", "zebralogic-1/v3",
                 "online-mmlupro", "online-aime2025"):
        summary = read_json(directory / name / "summary.json")
        complete &= summary["all_planned_records_present"]
        summaries[name] = summary
    original = load_items(directory / "inputs/zebralogic.jsonl")
    shard_ids = [set(i["id"] for i in load_items(directory / f"inputs/zebralogic-{j}.jsonl"))
                 for j in range(2)]
    if shard_ids[0] & shard_ids[1] or set.union(*shard_ids) != {i["id"] for i in original}:
        raise ValueError("ZebraLogic 전체 문항 범위가 다르거나 중복됐습니다")
    combined = {}
    for name in ("zebralogic-0/v3", "zebralogic-1/v3"):
        for g in summaries[name]["groups"]:
            key = json.dumps([g[k] for k in ("condition", "provider", "receiver", "ratio", "budget")])
            row = combined.setdefault(key, {k: g[k] for k in
                ("condition", "provider", "receiver", "ratio", "budget")})
            for field in ("expected_records", "n_records", "trace_complete_count", "trace_completion_n",
                          "empty_trace_count", "unfinished_trace_count", "invalid_trace_count"):
                row[field] = row.get(field, 0) + g.get(field, 0)
            row["correct"] = row.get("correct", 0) + round(g["accuracy"] * g["n_records"])
    for row in combined.values():
        row["accuracy"] = row["correct"] / row["expected_records"] if (
            row["n_records"] == row["expected_records"]) else None
    result = {"complete": bool(complete), "prompt_comparisons": comparison,
              "other_run_summaries": summaries, "protocol_fingerprint": plan["fingerprint"],
              "zebralogic_combined_counts": list(combined.values()),
              "zebralogic_selected_rows": len(original),
              "zebralogic_independent_puzzle_groups": len({i["puzzle_group_id"] for i in original}),
              "trace_completion_note": "Nonempty and closed think block; semantic validity still needs review.",
              "accuracy_margin": None, "performance_success_not_prejudged": True,
              "timing_note": "Offline sums are replay estimates; online_end_to_end_seconds is measured wall time.",
              "cost_note": "Tokens are model-specific input/output counts, not money, FLOPs or energy.",
              "deployment_note": "Online uses two resident GPUs; allocation costs and throughput are separate."}
    atomic_json(directory / "full_comparison.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prep = commands.add_parser("prepare")
    prep.add_argument("--inputs", required=True)
    prep.add_argument("--config", required=True)
    prep.add_argument("--output", required=True)
    prep.add_argument("--session-name", required=True)
    for name in ("run", "compare"):
        commands.add_parser(name).add_argument("directory")
    work = commands.add_parser("worker")
    work.add_argument("directory")
    work.add_argument("task")
    args = parser.parse_args()
    if args.command == "prepare":
        result = prepare_suite(args.inputs, args.config, args.output, session_name=args.session_name)
    elif args.command == "run":
        result = run_suite(args.directory)
    elif args.command == "worker":
        result = worker(args.directory, args.task)
    else:
        result = compare_full_suite(args.directory)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
