"""Run the ZebraLogic comparison after both upstream B experiments are audited."""
from __future__ import annotations

import argparse
import csv
import fcntl
import time
from pathlib import Path

from .controlled import IntegrityError, now, supervise, verify
from .core import atomic_json, digest, read_json
from .runner import locked
from .transition import review_template

UPSTREAM = {"mmlupro": (70, 2660), "aime2025": (30, 1140)}
READY = "complete_waiting_for_exposure_review"


def verify_completed_b(upstream, revision):
    if read_json(upstream / "queue-status.json")["state"] != READY:
        raise IntegrityError("MMLU-Pro와 AIME의 B 실행 완료가 필요합니다")
    for dataset, (questions, expected) in UPSTREAM.items():
        directory = upstream / dataset
        plan = read_json(directory / "protocol.json")
        fingerprint = plan["fingerprint"]
        body = {k: v for k, v in plan.items() if k != "fingerprint"}
        execution = read_json(directory / "execution.json")
        supervisor = read_json(directory / "supervisor_status.json")
        audit = read_json(directory / "audit.json")
        applied = read_json(directory / "first-pair-verified.json")
        if (digest(body) != fingerprint or plan["counts"] != {dataset: questions}
                or plan["purpose"] != "research" or execution["environment"]["backend"] != "transformers"
                or plan["code_revision"] != revision or execution["code_revision"] != revision
                or execution["code_digest"] != plan["code_digest"]
                or execution["protocol"] != fingerprint or len(plan["cases"]) != expected
                or supervisor["status"] != "complete" or supervisor["worker_exit_code"] != 0
                or not audit["integrity_ok"] or not audit["complete"] or audit["saved"] != expected
                or applied["protocol"] != fingerprint or applied["b_origin"] != revision
                or applied["code_digest"] != plan["code_digest"]):
            raise IntegrityError("앞선 B 실행의 완료·전환 문장 증거가 다릅니다: " + dataset)


def wait_for_b(upstream, receipt):
    status = upstream / "queue-status.json"
    cmdline = Path("/proc") / str(receipt["pid"]) / "cmdline"
    expected_arg = str(upstream / "after_aime.py").encode()
    while True:
        state = read_json(status)["state"] if status.exists() else None
        if state == READY:
            return
        if state == "blocked_or_failed":
            raise RuntimeError("앞선 B 실행이 중단됐습니다: " + str(status))
        try:
            alive = expected_arg in cmdline.read_bytes().split(b"\0")
        except FileNotFoundError:
            alive = False
        if not alive:
            if status.exists() and read_json(status)["state"] == READY:
                return
            raise RuntimeError("앞선 B 실행이 완료 확인 없이 종료됐습니다: " + str(upstream))
        time.sleep(60)


def write_comparison(directory, summary):
    columns = ("provider", "receiver", "requested_ratio", "questions", "solo_correct", "b_correct",
               "accuracy_change_pp", "solo_tokens_per_question", "b_sum_tokens_per_question",
               "solo_seconds_per_question", "b_sum_seconds_per_question")
    with (directory / "b-vs-solo.tsv").open("x", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t")
        writer.writerow(columns)
        for group in summary["b_vs_solo"]:
            solo, b = group["recipient_solo_full"], group["offline_b"]
            writer.writerow((group["provider"], group["receiver"], group["requested_ratio"], b["planned"],
                             solo["correct"], b["correct"], group["b_minus_solo"]["pipeline_success_rate_percentage_points"],
                             solo["mean_total_tokens"], b["mean_total_tokens"],
                             solo["mean_request_seconds"], b["mean_request_seconds"]))


def start(directory, upstream, lock):
    directory, upstream, lock = map(lambda p: Path(p).resolve(), (directory, upstream, lock))
    plan, config, _ = verify(directory)
    if (plan["purpose"] != "research" or plan["counts"] != {"zebralogic": 678}
            or len(plan["cases"]) != 6780 or config["seeds"] != [17] or not config.get("offline_b_only")
            or config["ratios"] != [0.25, 0.5, 0.75, 1.0]):
        raise IntegrityError("ZebraLogic 678문항의 첫 반복 오프라인 B와 단독 계획이 필요합니다")
    receipt = read_json(upstream / "queue-receipt.json")
    def status(state, **details):
        atomic_json(directory / "queue-status.json", {"state": state, "at_utc": now(), **details})

    with locked(directory / ".zebra-queue"):
        if (directory / "execution.json").exists():
            raise IntegrityError("이미 시작한 ZebraLogic 경로를 다시 실행할 수 없습니다")
        try:
            status("waiting_for_b", upstream=str(upstream), protocol=plan["fingerprint"],
                   code_revision=plan["code_revision"])
            wait_for_b(upstream, receipt)
            with lock.open("a+") as gpu_lock:
                fcntl.flock(gpu_lock, fcntl.LOCK_EX)
                verify_completed_b(upstream, receipt["code_revision"])
                status("running_zebralogic", protocol=plan["fingerprint"], code_revision=plan["code_revision"])
                supervise(directory)

            report = read_json(directory / "summary.json")
            applied = report["stop_instruction_verified_requests_by_receiver"]
            if (not report["integrity_ok"] or not report["complete"] or len(report["b_vs_solo"]) != 8
                    or any(applied.get(model, 0) < 1 for model in config["models"])):
                raise IntegrityError("ZebraLogic 완료 기록과 두 수신 모델의 실제 전환 문장을 확인할 수 없습니다")
            write_comparison(directory, report)
            review_template(directory, directory / "exposure-review.jsonl")
            status("complete", prompt_requests_verified=applied, comparison="b-vs-solo.tsv",
                   summary="summary.json", exposure_review="exposure-review.jsonl")
        except BaseException as error:
            status("blocked_or_failed", error_type=type(error).__name__, error=str(error))
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory")
    parser.add_argument("--after-b", required=True)
    parser.add_argument("--gpu-lock", required=True)
    args = parser.parse_args()
    start(args.directory, args.after_b, args.gpu_lock)


if __name__ == "__main__":
    main()
