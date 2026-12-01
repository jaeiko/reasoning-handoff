"""Time a fresh AIME donor and receiver on one clock, including the actual handoff."""

import argparse
import collections
import fcntl
import hashlib
import json
import os
import platform
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
AUDIT = HERE.parent / "paired-dispatch-1130-r1"
FIRST_IDS = (2, 3, 8, 10, 12, 13, 14, 15, 19, 20, 25, 26, 27, 28, 29)
VERSION = "aime-continuous-1"
OFF = ("off_A", "off_B")
CAPS = (8192, 16384, 36864)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def delta(start, end):
    require(
        isinstance(start, int) and isinstance(end, int) and end >= start,
        "invalid monotonic timestamps",
    )
    return (end - start) / 1e9


def metric(rows, expected):
    valid = [r for r in rows if r["state"] == "measured"]
    complete = len(rows) == len(valid) == expected and expected > 0
    return {
        "expected": expected,
        "attempted": len(rows),
        "timed": len(valid),
        "correct_on_measured": sum(bool(x["correct"]) for x in valid),
        "mean_generated": sum(x["generated"] for x in valid) / expected if complete else None,
        "mean_input": sum(x["input_tokens"] for x in valid) / expected if complete else None,
        "mean_seconds": sum(x["seconds"] for x in valid) / expected if complete else None,
    }


def sha(s):
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def sync(model):
    require(str(model.device).startswith("cuda"), "real CUDA inference is required")
    model.torch.cuda.synchronize(model.device)


def fresh(a, models, item, config, job, reference):
    """Reference retrieval and scoring/report serialization are outside the primary clock."""
    receiver = models[job["receiver"]]
    donor = models[job["provider"]] if job["provider"] else None
    journal = a.study.Request() if donor else None
    if donor:
        sync(donor)
    sync(receiver)
    utc_clock = time.time_ns()
    marks = {"start": time.perf_counter_ns()}
    source_stages = []
    delivered = ""
    if donor:
        gen = a.ctl.thought(journal, donor, item, 17, config, job["budget"], "", "donor_thought")
        sync(donor)
        marks["donor_stop"] = time.perf_counter_ns()
        source_stages = journal.active["stages"]
        # The original online sender removes an incomplete final UTF-8 character.
        # Charge all emitted IDs, but send only the same valid prefix as the first run.
        same_ids = gen["output"]["ids"] == reference["ids"]
        delivered = gen["text"]
        if (same_ids and sha(delivered) != reference["text_sha"]
                and "original" in job.get("kinds", ())
                and reference["prefix_tokens"] < len(gen["ids"])):
            prefix = a.ctl.cut_trace(gen["ids"], donor.tokenizer, 1.0, "token")
            require(prefix["tokens"] == reference["prefix_tokens"]
                    and prefix["token_ids"] == gen["ids"][:prefix["tokens"]],
                    "original online prefix boundary changed")
            delivered = prefix["text"]
        if not same_ids or sha(delivered) != reference["text_sha"]:
            return dict(
                state="different_donor_output",
                seconds=None,
                marks=marks,
                utc_start_ns=utc_clock,
                donor_stages=source_stages,
                receiver_raw=None,
            )
        budget, prefix, prompt = a.packet(receiver, item, job["arm"], delivered)
        require(prompt == reference["prompt"], "receiver would get a different prompt")
        marks["receiver_start"] = time.perf_counter_ns()
        result = a.study.solve(receiver, item, config, budget, prefix)
    else:
        marks["receiver_start"] = marks["start"]
        result = a.study.solve(receiver, item, config, "full")
    sync(receiver)
    marks["end"] = time.perf_counter_ns()
    duration = delta(marks["start"], marks["end"])
    timing = {"receiver_seconds": delta(marks["receiver_start"], marks["end"])}
    if donor:
        timing.update(
            donor_seconds=delta(marks["start"], marks["donor_stop"]),
            handoff_seconds=delta(marks["donor_stop"], marks["receiver_start"]),
        )
        require(
            abs(sum(timing.values()) - duration) < 1e-7, "elapsed intervals do not partition total"
        )
        a.check_request(result, reference["prompt"], item, receiver, result["status"])
    else:
        require(
            result["stages"] and result["stages"][0]["prompt"] == reference["prompt"],
            "solo prompt differs from the reference",
        )
    require(
        result["stages"]
        and result["stages"][0]["seed"] == a.study.case_seed(17, item["id"], receiver.spec.key),
        "different receiver seed",
    )
    inputs, outputs = a.study.stage_counts(source_stages + result["stages"])
    return dict(
        state="measured",
        answer_status=result["status"],
        correct=bool(result["evaluation"].get("correct") and result["status"] == "completed"),
        answer=result["evaluation"].get("answer"),
        seconds=duration,
        marks=marks,
        **timing,
        utc_start_ns=utc_clock,
        generated=outputs,
        input_tokens=inputs,
        donor_stages=source_stages,
        receiver_raw=result,
        transmitted_text=delivered,
    )


def get_pairs(a):
    pairs = {}
    for path in (AUDIT / "pairs").glob("*.json"):
        pair = json.loads(path.read_bytes())
        key = pair["key"]
        if key[:2] != ["aime_online", "online"]:
            continue
        _, _, item, seed, donor, model, cap, arm, _ = key
        require(
            seed == 17 and model == a.study.other(donor) and cap in CAPS and arm in OFF,
            "unexpected AIME comparison",
        )
        receipt = AUDIT / "decisions" / path.name
        require(sha(receipt.read_text()) == pair["decision_sha"], "decision receipt mismatch")
        label = (item, donor, cap, arm)
        require(label not in pairs, "duplicate AIME comparison")
        pairs[label] = pair
    return pairs


def plan(a, item_ids, pairs):
    jobs = []
    for item in item_ids:
        for provider in a.study.MODEL_KEYS:
            receiver = a.study.other(provider)
            jobs.append(
                dict(
                    item=item,
                    provider=None,
                    receiver=receiver,
                    arm="solo",
                    cap=None,
                    budget=None,
                    kinds=["solo"],
                )
            )
            for cap in CAPS:
                for arm in OFF:
                    key = (item, provider, cap, arm)
                    require(key in pairs, "missing original " + str(key))
                    pair = pairs[key]
                    base = dict(
                        item=item,
                        provider=provider,
                        receiver=receiver,
                        arm=arm,
                        cap=cap,
                        source_key=pair["key"],
                        original=pair["original_record"],
                        receipt=pair["decision_sha"],
                    )
                    same = (
                        pair["action"] == "keep"
                        and pair["review"] == "verified_original_trace"
                        and pair.get("corrected_delivered")
                    )
                    jobs.append(
                        dict(
                            base,
                            kinds=["original", "preanswer"] if same else ["original"],
                            budget=cap,
                            available=pair["original_delivered"],
                        )
                    )
                    if not same:
                        ok = (
                            pair["review"] == "verified_original_trace"
                            and pair["action"] == "cut"
                            and pair.get("corrected_delivered")
                            and pair.get("prefix_tokens", 0) > 0
                        )
                        jobs.append(
                            dict(
                                base,
                                kinds=["preanswer"],
                                budget=pair.get("prefix_tokens"),
                                available=bool(ok),
                                receiver_file=pair.get("receiver_file"),
                                receiver_record=pair.get("receiver_record"),
                                cut_sha=pair.get("cut_sha"),
                                reason=pair.get("status") if not ok else None,
                            )
                        )
    return jobs


def reference(a, store, item, job):
    if not job["provider"]:
        cond = a.ctl.baseline(item, 17, job["receiver"])
        path = a.base.ARCHIVE / "aime2025" / "records" / (a.digest(cond) + ".json")
        old = a.past.raw_file(path)
        require(old["condition"] == cond, "wrong solo control")
        return {"prompt": old["stages"][0]["prompt"]}
    old = store.read("results", tuple(job["source_key"]))
    require(old and old["record_digest"] == job["original"], "archived handoff differs")
    source = store.read("sources", a.study.source_key("online", item, job["provider"], job["cap"]))
    require(source and source["record_digest"] == old["source_ref"], "archived donor differs")
    ids = source["stages"][0]["generation"]["ids"]
    if job["kinds"] == ["preanswer"]:
        path = Path(job["receiver_file"])
        prior = a.past.raw_file(path if path.is_absolute() else AUDIT / path)
        require(prior["record_digest"] == job["receiver_record"], "mismatched reference receiver")
        raw = prior["raw"]
        if "cut_text" in prior:
            require(
                sha(prior["cut_text"]) == job["cut_sha"]
                and old["prefix_text"].startswith(prior["cut_text"]),
                "incorrect reviewed cut",
            )
        return dict(
            ids=ids[: job["budget"]], text_sha=job["cut_sha"], prompt=raw["stages"][0]["prompt"]
        )
    return dict(ids=ids, text_sha=sha(old["prefix_text"]), prefix_tokens=old["prefix_tokens"],
                prompt=old["receiver_raw"]["stages"][0]["prompt"])


def result_path(a, job):
    return HERE / "results" / (a.digest([VERSION, job]) + ".json.gz")


def save_result(a, models, configs, job, row):
    a.past.save_trial(result_path(a, job), dict(
        version=VERSION, job=job, pid=os.getpid(), host=platform.node(),
        boot=Path("/proc/sys/kernel/random/boot_id").read_text().strip(),
        clock="perf_counter_ns", code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        configuration_sha256=a.digest(configs["aime2025"]),
        gpu={k: m.metadata for k, m in models.items()}, **row))


def retry_original_prefixes(a, store, items, configs):
    """Revisit only identical donor tokens that the earlier packet check rejected."""
    plan_record = json.loads((HERE / "all-plan.json").read_bytes())
    require(plan_record["version"] == VERSION, "different timing plan")
    jobs = plan_record["jobs"]
    pending = []
    for job in jobs:
        if "original" not in job["kinds"]:
            continue
        path = result_path(a, job)
        old = a.past.raw_file(path)
        require(old["job"] == job and old["version"] == VERSION, "wrong prior clock record")
        if old["state"] != "different_donor_output":
            continue
        ref = reference(a, store, items[job["item"]], job)
        stages = old.get("donor_stages") or []
        if (len(stages) == 1 and stages[0]["generation"]["ids"] == ref["ids"]
                and ref["prefix_tokens"] < len(ref["ids"])):
            pending.append((job, old, ref))
    repaired = []
    failed = []
    status_file = HERE / "prefix-retry-status.json"
    if not pending and status_file.exists():
        return
    if pending:
        previous = HERE / "prefix-retry-attempts"
        previous.mkdir(exist_ok=True)
        models = a.study.load_models(a.base.ARCHIVE, configs)
        try:
            for job, old, ref in pending:
                row = fresh(a, models, items[job["item"]], configs["aime2025"], job, ref)
                path = result_path(a, job)
                require(a.past.raw_file(path)["record_digest"] == old["record_digest"],
                        "clock result changed during retry")
                record_id = old["record_digest"]
                backup = previous / (record_id + ".json.gz")
                if not backup.exists():
                    os.link(path, backup)
                require(a.past.raw_file(backup)["record_digest"] == record_id, "wrong saved attempt")
                row["retry_of"] = record_id
                if row["state"] == "measured":
                    save_result(a, models, configs, job, row)
                    repaired.append(record_id)
                else:
                    a.past.save_trial(previous / (record_id + "-retry.json.gz"), dict(job=job, **row))
                    failed.append(record_id)
        finally:
            for model in models.values():
                model.close()
    first = {f"aime2025/test/{item}" for item in FIRST_IDS}
    summarize(a, [j for j in jobs if j["item"] in first], "first15-summary")
    summarize(a, jobs, "all30-summary")
    a.past.write(status_file,
                 dict(at=a.study.now(), retried=len(pending), repaired=repaired, failed=failed))
    print("Verified prefix retries", len(pending), "measured", len(repaired), "failed", len(failed), flush=True)


def summarize(a, jobs, name):
    groups = collections.defaultdict(list)
    counts = collections.Counter()
    for job in jobs:
        path = result_path(a, job)
        saved = a.past.raw_file(path) if path.exists() else None
        if saved:
            require(saved["job"] == job and saved["version"] == VERSION, "stale timing row")
        for kind in job["kinds"]:
            key = (job["receiver"], job["arm"], job["cap"], kind)
            counts[key] += 1
            if saved:
                groups[key].append(
                    {
                        field: saved.get(field)
                        for field in ("state", "seconds", "correct", "generated", "input_tokens")
                    }
                )
    table = [
        dict(receiver=k[0], arm=k[1], cap=k[2], condition=k[3], **metric(groups[k], v))
        for k, v in counts.items()
    ]
    a.past.write(HERE / (name + ".json"), dict(as_of=a.study.now(), groups=table))


def main(mode):
    sys.path.insert(0, str(AUDIT))
    from deployment import verify

    verify()
    import runtime_audit as a

    data, configs, _, signature = a.base.setup()
    items = {r["id"]: r for r in data["aime2025"]}
    store = a.study.Files(a.N, signature)
    if mode == "repair":
        return retry_original_prefixes(a, store, items, configs)
    pairs = get_pairs(a)
    cohort = [f"aime2025/test/{n}" for n in FIRST_IDS]
    ordered = cohort + [i for i in items if i not in cohort]
    jobs = plan(a, ordered if mode == "all" else cohort, pairs)
    first_jobs = [j for j in jobs if j["item"] in cohort]
    # Shortest pre-reviewed stop in the first 15, chosen without using the receiver's answer.
    pilot = min(
        (
            j
            for j in first_jobs
            if j["kinds"] == ["preanswer"] and j["available"] and j["arm"] == "off_B"
        ),
        key=lambda j: (j["budget"], j["item"], j["cap"]),
    )
    if mode in ("check", "pilot"):
        disputed = next(j for j in plan(a, ["aime2025/test/16"], pairs)
                        if j["provider"] == "qwen3_8b" and j["cap"] == 8192
                        and j["arm"] == "off_B" and j["kinds"] == ["preanswer"])
        require(disputed["budget"] == 2361 and disputed["available"], "disputed timing reference changed")
        jobs = [disputed, pilot]
    if mode == "check":
        ref = reference(a, store, items[pilot["item"]], pilot)
        require(
            len(ref["ids"]) == pilot["budget"] and len(first_jobs) >= 180,
            "bad pilot or comparison coverage",
        )
        reference(a, store, items[cohort[0]], next(j for j in first_jobs if not j["provider"]))
        print("checked", len(pairs), len(first_jobs), pilot["item"], pilot["budget"], flush=True)
        return
    a.past.write(HERE / (mode + "-plan.json"), dict(version=VERSION, jobs=jobs))
    models = a.study.load_models(a.base.ARCHIVE, configs)
    try:
        for job in jobs:
            path = result_path(a, job)
            if path.is_file():
                old = a.past.raw_file(path)
                require(
                    old["version"] == VERSION and old["job"] == job,
                    "saved measurement belongs to a different job",
                )
                continue
            a.past.write(HERE / "activity.json", dict(phase=mode, at=a.study.now(), job=job))
            if job.get("available", True):
                it = items[job["item"]]
                ref = reference(a, store, it, job)
                row = fresh(a, models, it, configs[it["dataset"]], job, ref)
            else:
                row = {"state": "no_verified_transfer", "seconds": None}
            save_result(a, models, configs, job, row)
            print(
                job["item"], job["receiver"], job["kinds"], row["state"], row["seconds"], flush=True
            )
            if mode == "all" and job is first_jobs[-1]:
                summarize(a, first_jobs, "first15-summary")
        if mode == "all":
            summarize(a, first_jobs, "first15-summary")
            summarize(a, jobs, "all30-summary")
        else:
            require(
                all(a.past.raw_file(result_path(a, j))["state"] == "measured" for j in jobs),
                "pilot did not reproduce donor",
            )
    finally:
        for model in models.values():
            model.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("check", "pilot", "all", "repair"))
    args = parser.parse_args()
    with (HERE / "measurement.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        main(args.mode)
