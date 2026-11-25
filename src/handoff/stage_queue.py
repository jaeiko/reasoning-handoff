"""Prepare, qualify, and run the finite cross-dataset school GPU queue."""

import argparse
import fcntl
import json
import os
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

from . import aime_actionable, aime_core_handoff, verified_handoff, stage_domains
from .controlled import (
    AIME_STAGE_PROTOCOLS, IntegrityError, Journal, audit, now, prepare, read_json, revision, verify,
)
from .core import atomic_json, digest
from .runner import locked
from .stage_study import ROOT, measure, received_hint, report, stage_method, verified_handoff_metrics


JOBS = (("aime2025", 256), ("aime2025", 2048), ("musr", 256), ("supergpqa", 256))
SEEDS = [17, 29, 43]
REVIEW_FILE = "semantic-review.json"


def export(name, source_file, output):
    items, source = stage_domains.prepare_rows(name, source_file)
    meta = {
        "source": source,
        "content_sha256": digest(items),
        "count": len(items),
        "ids": [i["id"] for i in items],
    }
    stage_domains.verify_input(name, items, meta)
    output.mkdir(parents=True, exist_ok=True)
    file = output / (name + ".jsonl")
    with file.open("x", encoding="utf-8") as out:
        for item in items:
            out.write(json.dumps(item, ensure_ascii=False) + "\n")
    with Path(str(file) + ".meta.json").open("x", encoding="utf-8") as out:
        json.dump(meta, out, ensure_ascii=False, indent=2)


def scheduled(protocol):
    if protocol is None:
        return JOBS
    if protocol == aime_actionable.PROTOCOL:
        return (("aime2025", 2048),)
    if protocol == aime_core_handoff.PROTOCOL:
        return (("aime2025", aime_core_handoff.CONTEXT),)
    if protocol == verified_handoff.PROTOCOL:
        return tuple((name, aime_core_handoff.CONTEXT) for name in verified_handoff.DATASETS)
    raise IntegrityError("Unknown queue protocol")


def configure(inputs, output, session, protocol=None, provider=None, *, self_stop=False):
    if provider is not None and protocol not in AIME_STAGE_PROTOCOLS:
        raise ValueError("An explicit provider requires the AIME stopping protocol")
    if self_stop and protocol != verified_handoff.PROTOCOL:
        raise ValueError("Self-stop requires the verified pre-answer protocol")
    output.mkdir(parents=True, exist_ok=False)
    jobs = []
    for name, cap in scheduled(protocol):
        tag = f"{name}-{cap}"
        conf = read_json(ROOT / "configs/pilot_mmlupro_evidence.json")
        del conf["evidence_pilot"]
        conf.update(
            stage_pilot=True,
            seeds=SEEDS,
            online_datasets=[name],
        )
        if cap == aime_core_handoff.CONTEXT:
            conf.update(online_budgets=[], online_short_source_budget=None, full_thinking_tokens=None)
        else:
            conf.update(online_budgets=[cap], online_short_source_budget=cap)
        if protocol:
            conf["stage_protocol"] = protocol
        if provider is not None:
            conf["stage_provider"] = provider
        if self_stop:
            conf["stage_self_stop"] = True
        cfg = output / (tag + ".config.json")
        atomic_json(cfg, conf)
        plan = prepare(
            inputs,
            cfg,
            output / tag,
            purpose="stage_study" if name == "mmlupro" else "domain_stage",
            datasets=[name],
            counts={name: 24 if name == "mmlupro" else stage_domains.COUNTS[name]},
            session=session,
        )
        jobs.append({"name": tag, "cases": len(plan["cases"]), "fingerprint": plan["fingerprint"]})
    queue = {"revision": revision(), "created": now(), "jobs": jobs}
    if protocol:
        queue["stage_protocol"] = protocol
    if provider is not None:
        queue["stage_provider"] = provider
    if self_stop:
        queue["stage_self_stop"] = True
    atomic_json(output / "queue.json", queue)
    return queue


def qualify(path, expected):
    plan, cfg, _ = verify(path)
    a = audit(path)
    expected_cues = Counter(c["receiver"] for c in plan["cases"][:expected]
                            if c.get("answer_transition") == "stop_instruction")
    if (
        not a["integrity_ok"]
        or a["saved"] != expected
        or set(a["statuses"]) - {"completed", "quality_failure"}
        or a["stop_instruction_verified_requests_by_receiver"] != dict(expected_cues)
    ):
        raise IntegrityError(f"Pilot protocol, count or generation check failed: {a}")
    rows = [read_json(f) for f in (path / "records").glob("*.json")]
    outcomes = Counter()
    verified_records = []
    by_method = defaultdict(list)
    for r in rows:
        c = r["condition"]
        by_method[stage_method(c)].append(r)
        if c["provider"] is not None:
            outcomes[(c["stage_cut"], r["stage_disposition"])] += 1
            if r.get("stage_disposition") == verified_handoff.ACCEPTED and received_hint(r):
                verified_records.append(r["record_digest"])
    inspected = cfg.get("stage_protocol") == verified_handoff.PROTOCOL
    if inspected and not verified_records:
        raise IntegrityError(f"No verified hint reached the receiver in the initial cases: {outcomes}")
    result = {
        "protocol": plan["fingerprint"],
        "caps": cfg["online_budgets"],
        "saved": a["saved"],
        "generation_statuses": a["statuses"],
        "cue_checked": sum(expected_cues.values()),
        "donor_outcomes": {"/".join(k): v for k, v in outcomes.items()},
    }
    if inspected:
        result["verified_records"] = sorted(verified_records)
        result["initial_results"] = {name: measure(records) for name, records in by_method.items()}
        result["verified_handoff"] = verified_handoff_metrics(by_method[verified_handoff.METHOD])
    return result


def review_verified(path, note, *, reject=False):
    plan, cfg, _ = verify(path)
    if cfg.get("stage_protocol") != verified_handoff.PROTOCOL or not note.strip():
        raise ValueError("A written review of the actual verified hint is required")
    first = 2 * min(verified_handoff.FIRST_PAIRS, sum(plan["counts"].values()))
    checked = qualify(path, first)
    target = path / REVIEW_FILE
    with locked(path / ".review"):
        if target.exists():
            raise FileExistsError(target)
        atomic_json(target, {"at": now(), "protocol": plan["fingerprint"],
                             "reviewed_records": checked["verified_records"],
                             "decision": "rejected" if reject else "accepted",
                             "content_review": note.strip()})


def check_review(path, first, fingerprint):
    reviewed = read_json(path / REVIEW_FILE)
    checked = qualify(path, first)
    if (reviewed.get("decision", "accepted") != "accepted"
            or reviewed["protocol"] != fingerprint
            or reviewed["reviewed_records"] != checked["verified_records"]
            or not reviewed["content_review"].strip()):
        raise IntegrityError("The actual transferred traces did not pass content review")


def summarize_run(path):
    a = audit(path)
    if not a["integrity_ok"] or not a["complete"]:
        raise IntegrityError("Incomplete or inconsistent run; see audit.json")
    result, template = report(path)
    atomic_json(path / "paired-results.json", result)
    atomic_json(path / "exposure-review-template.json", template)
    # Every row, including runtime failures, remains accessible, even before manual exposure review.
    plan, _, _ = verify(path)
    journal = Journal(path, plan, "transformers")
    with (path / "paired-answers.jsonl").open("x", encoding="utf-8") as out:
        for c in plan["cases"]:
            r = journal.get(c)
            item = {
                "id": c["item_id"],
                "seed": c["seed"],
                "method": stage_method(c),
                "answer": r.get("evaluation", {}).get("answer"),
                "correct": r.get("evaluation", {}).get("correct"),
                "status": r["status"],
                "donor": r.get("stage_disposition"),
                "hint": r.get("transferred_text"),
                "cost": r["cost"],
                "record": r["record_digest"],
            }
            out.write(json.dumps(item, ensure_ascii=False) + "\n")


def _queue_status(root, *, resume_verified):
    q = read_json(root / "queue.json")
    if q["revision"] != revision() or [j["name"] for j in q["jobs"]] != [
        f"{n}-{c}" for n, c in scheduled(q.get("stage_protocol"))
    ]:
        raise IntegrityError("Queue revision or job order differs")
    verified_queue = q.get("stage_protocol") == verified_handoff.PROTOCOL
    status = {
        "revision": q["revision"],
        "started": now(),
        "jobs": {j["name"]: "waiting" for j in q["jobs"]},
    }
    state = root / "queue-status.json"
    if resume_verified:
        if not verified_queue:
            raise IntegrityError("Only the reviewed live-verification queue can resume here")
        status = read_json(state)
        if set(status["jobs"].values()) != {"awaiting_semantic_review"}:
            raise IntegrityError("The live qualification phase has not passed")
        status.pop("finished", None)
        status["main_started"] = now()
    elif state.exists():
        raise FileExistsError("This queue has already started")
    atomic_json(state, status)
    return q, status, state


def _run_queued_job(root, q, j, status, state, *, resume_verified):
    name = j["name"]
    path = root / name
    try:
        plan, config, _ = verify(path)
        if (config.get("stage_protocol") != q.get("stage_protocol")
                or config.get("stage_provider") != q.get("stage_provider")
                or config.get("stage_self_stop") != q.get("stage_self_stop")):
            raise IntegrityError("Prepared job uses a different protocol, provider or control")
        if plan["fingerprint"] != j["fingerprint"] or len(plan["cases"]) != j["cases"]:
            raise IntegrityError("Prepared job fingerprint differs")
        verified_queue = q.get("stage_protocol") == verified_handoff.PROTOCOL
        first = (2 * verified_handoff.FIRST_PAIRS if verified_queue
                 else 2 if q.get("stage_protocol") == aime_core_handoff.PROTOCOL else 15)
        if resume_verified:
            check_review(path, first, plan["fingerprint"])
        status["jobs"][name] = "checking_gpu"
        atomic_json(state, status)
        while subprocess.check_output(
            ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader,nounits"],
            text=True,
        ).strip():
            time.sleep(30)
        command = [sys.executable, "-m", "handoff.controlled", "run", str(path)]
        with (path / "launch.log").open("a" if resume_verified else "x", encoding="utf-8") as log:
            if not resume_verified:
                status["jobs"][name] = f"running_first_{first}"
                atomic_json(state, status)
                subprocess.run(
                    command + ["--max-cases", str(first)],
                    check=True,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                )
                atomic_json(path / f"first-{first}-audit.json", qualify(path, first))
                if verified_queue:
                    status["jobs"][name] = "awaiting_semantic_review"
                    atomic_json(state, status)
                    return
            status["jobs"][name] = "running_remaining"
            atomic_json(state, status)
            subprocess.run(
                command + ["--resume"], check=True, stdout=log, stderr=subprocess.STDOUT
            )
        summarize_run(path)
        status["jobs"][name] = "complete"
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
        status["jobs"][name] = "failed"
        atomic_json(
            path / "queue-error.json",
            {"at": now(), "type": type(exc).__name__, "message": str(exc)},
        )
    status["updated"] = now()
    atomic_json(state, status)


def _run_queues(roots, *, resume_verified=False):
    # Share the GPU lock and alternate directions within each dataset.
    queues = [_queue_status(root, resume_verified=resume_verified) for root in roots]
    for jobs in zip(*(q["jobs"] for q, _, _ in queues), strict=True):
        for root, (q, status, state), job in zip(roots, queues, jobs, strict=True):
            _run_queued_job(root, q, job, status, state, resume_verified=resume_verified)
    for _, status, state in queues:
        status["finished"] = now()
        atomic_json(state, status)
    if any("failed" in status["jobs"].values() for _, status, _ in queues):
        raise RuntimeError("One or more jobs failed; individual records and errors are preserved")


def run_queue(root, *, resume_verified=False):
    _run_queues([root], resume_verified=resume_verified)


def reserve(root, lock, *, resume_verified=False):
    filename = "main-reservation.json" if resume_verified else "queue-reservation.json"
    with (root / filename).open("x", encoding="utf-8") as receipt:
        json.dump({"reserved": now(), "pid": os.getpid(), "revision": revision(),
                   "lock": str(lock.resolve())}, receipt, indent=2)


def run_bidirectional(roots, lock):
    queues = [read_json(root / "queue.json") for root in roots]
    names = [f"{dataset}-{cap}" for dataset, cap in scheduled(verified_handoff.PROTOCOL)]
    if ({q.get("stage_provider") for q in queues} != {"qwen3_4b", "qwen3_8b"}
            or queues[0].get("stage_self_stop") != queues[1].get("stage_self_stop")
            or any(q.get("stage_protocol") != verified_handoff.PROTOCOL
                   or [job["name"] for job in q["jobs"]] != names for q in queues)):
        raise IntegrityError("Use both directions of the same verified three-dataset experiment")
    jobs = {}
    for name in names:
        matched = [verify(root / name) for root in roots]
        left, right = (entry[0] for entry in matched)
        if left["files"] != right["files"] or left["session"] != right["session"]:
            raise IntegrityError(f"The directions use different frozen inputs or sessions: {name}")
        for root, (plan, _, _) in zip(roots, matched):
            jobs[root / name] = plan["fingerprint"]

    with lock.open("a") as gpu:
        fcntl.flock(gpu, fcntl.LOCK_EX)
        for root in roots:
            reserve(root, lock)
        _run_queues(roots)

    first = 2 * verified_handoff.FIRST_PAIRS
    pending = jobs.copy()
    while pending:
        for path in list(pending):
            if (path / REVIEW_FILE).is_file():
                check_review(path, first, pending[path])
                del pending[path]
        if pending:
            time.sleep(5)

    with lock.open("a") as gpu:
        fcntl.flock(gpu, fcntl.LOCK_EX)
        for root in roots:
            reserve(root, lock, resume_verified=True)
        _run_queues(roots, resume_verified=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="cmd", required=True)
    exp = sub.add_parser("export")
    exp.add_argument("dataset", choices=stage_domains.COUNTS)
    exp.add_argument("source", type=Path)
    exp.add_argument("output", type=Path)
    prep = sub.add_parser("prepare")
    prep.add_argument("inputs", type=Path)
    prep.add_argument("output", type=Path)
    prep.add_argument("--session")
    prep.add_argument("--protocol", choices=sorted(AIME_STAGE_PROTOCOLS))
    prep.add_argument("--provider", choices=["qwen3_4b", "qwen3_8b"],
                      help="Model producing the unfinished AIME hint")
    prep.add_argument("--self-stop", action="store_true",
                      help="Also stop the receiver's own reasoning at the same type of verified boundary")
    work = sub.add_parser("run")
    work.add_argument("root", type=Path)
    work.add_argument(
        "--lock", type=Path, required=True, help="Shared school GPU lock used by all experiments"
    )
    work.add_argument("--resume-verified", action="store_true")
    both = sub.add_parser("run-bidirectional")
    both.add_argument("roots", type=Path, nargs=2)
    both.add_argument("--lock", type=Path, required=True)
    review = sub.add_parser("review")
    review.add_argument("job", type=Path)
    review.add_argument("--note", required=True)
    review.add_argument("--reject", action="store_true")
    args = cli.parse_args()
    if args.cmd == "export":
        export(args.dataset, args.source, args.output)
    elif args.cmd == "prepare":
        print(json.dumps(configure(args.inputs, args.output, args.session, args.protocol,
                                   args.provider, self_stop=args.self_stop), indent=2))
    elif args.cmd == "review":
        review_verified(args.job, args.note, reject=args.reject)
    elif args.cmd == "run-bidirectional":
        run_bidirectional([root.resolve() for root in args.roots], args.lock)
    else:
        reserve(args.root, args.lock, resume_verified=args.resume_verified)
        with args.lock.open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            run_queue(args.root, resume_verified=args.resume_verified)


if __name__ == "__main__":
    main()
