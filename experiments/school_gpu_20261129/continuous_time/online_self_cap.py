"""Online same-cap receiver control with the professor's sentence (AIME 2025).

Why: the original online "solo at the same cap" control let the receiver think up to
the cap and then force-closed with ``</think>`` only.  The handoff arm, in contrast,
ends the transferred reasoning with the professor's sentence and ``</think>``.  That
makes the two arms differ in the answer prompt, not only in whose reasoning is read.

This control matches the offline "receiver's own trace at the same ratio" control:
the receiver reads ITS OWN online reasoning, cut at the same cap (and, for the
screened role, cut just before its own first answer exposure), followed by the
same ``off_B`` packet as the handoff.  Only the answer is generated again.

Inputs are the one-clock AIME measurements (``aime-continuous-time-1130-v1``):
when model R was the donor, that record holds the exact text R transmitted at
each cap, and ``donor_seconds`` is the time R needed to write it on one clock.
The control's elapsed time is therefore ``own donor_seconds + answer seconds``,
the same partition used for the handoff (donor + handoff + receiver).

Nothing here modifies existing records.  Results go to ``<out>/results``.

Modes
  check   CPU only.  Builds every job, rebuilds every receiver prompt with the
          pinned tokenizers, and verifies the professor's sentence and closing tag.
  run     GPU.  Refuses to start while any other process is using a GPU.
  report  CPU only.  Writes the paired comparison table from saved results.
"""

import argparse
import collections
import csv
import fcntl
import gzip
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

VERSION = "online-self-cap-v1"
PHRASE = ("Considering the limited time by the user, I have to give the solution "
          "based on the thinking directly now.")
CAPS = (8192, 16384, 36864)
ROLES = ("original", "screened")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def read_any(path):
    data = path.read_bytes()
    if path.suffix == ".gz":
        data = gzip.decompress(data)
    return json.loads(data)


def roles_of(kinds):
    """Map a one-clock job's kinds to report roles."""
    out = []
    if "original" in kinds:
        out.append("original")
    if "preanswer" in kinds:
        out.append("screened")
    return out


def load_clock(clock_dir):
    """Read every measured one-clock AIME handoff record, keyed by job identity."""
    rows = []
    for path in sorted((clock_dir / "results").glob("*.json.gz")):
        rec = read_any(path)
        job = rec["job"]
        if not job.get("provider") or job.get("arm") != "off_B":
            continue
        require(job["cap"] in CAPS, "unexpected online cap " + str(job["cap"]))
        rows.append(dict(path=path, job=job, rec=rec))
    return rows


def plan(clock_rows, other):
    """One control per (item, receiver R, cap, role): R answers what R itself sent.

    The handoff to R used the OTHER model's text.  R's own text at the same cap
    and role comes from the one-clock record where R was the donor.
    """
    own = {}
    handoff = {}
    for row in clock_rows:
        job, rec = row["job"], row["rec"]
        for role in roles_of(job["kinds"]):
            label = (job["item"], job["provider"], job["cap"], role)
            require(label not in own, "duplicate one-clock record for " + str(label))
            own[label] = row
            # The same record is the handoff whose receiver is other(provider).
            handoff[(job["item"], job["receiver"], job["cap"], role)] = row
    jobs = []
    for (item, model, cap, role), row in sorted(own.items()):
        rec = row["rec"]
        require(row["job"]["receiver"] == other(model), "unexpected model pair")
        available = rec.get("state") == "measured" and bool(rec.get("transmitted_text", "").strip())
        jobs.append(dict(
            version=VERSION, item=item, receiver=model, cap=cap, role=role,
            own_clock_record=rec.get("record_digest"),
            own_text_sha=sha(rec["transmitted_text"]) if available else None,
            available=available,
            handoff_clock_record=(handoff.get((item, model, cap, role)) or {}).get("rec", {}).get("record_digest"),
        ))
    return jobs, own, handoff


def job_id(job):
    return hashlib.sha256(json.dumps(job, sort_keys=True).encode()).hexdigest()


def result_path(out, job):
    return out / "results" / (job_id(job) + ".json.gz")


def check_prompt(prompt, text):
    tail = prompt.rsplit("<think>\n", 1)[1]
    require(tail.startswith(text), "receiver prompt does not start with the receiver's own text")
    require(tail.count(PHRASE) == 1 and tail.endswith(PHRASE + "\n</think>\n\n"),
            "receiver prompt does not end with the professor's sentence and </think>")


def gpu_busy(limit_mib=1500):
    """GPUs whose memory is already in use (process lists are unreliable inside containers)."""
    out = subprocess.run(
        ["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"],
        capture_output=True, text=True, check=True).stdout
    used = [line.split(",") for line in out.splitlines() if line.strip()]
    return [f"gpu{i.strip()}={m.strip()}MiB" for i, m in used if int(m) > limit_mib]


def answer(a, models, items, configs, job, own):
    """Generate only the answer to the receiver's own transmitted text."""
    rec = own[(job["item"], job["receiver"], job["cap"], job["role"])]["rec"]
    text = rec["transmitted_text"]
    require(sha(text) == job["own_text_sha"], "own transmitted text changed")
    model = models[job["receiver"]]
    item = items[job["item"]]
    budget, wrapped, prompt = a.packet(model, item, "off_B", text)
    require(budget == 0, "the same-cap control must answer immediately")
    check_prompt(prompt, text)
    model.torch.cuda.synchronize(model.device)
    start = time.perf_counter_ns()
    raw = a.study.solve(model, item, configs[item["dataset"]], budget, wrapped)
    model.torch.cuda.synchronize(model.device)
    seconds = (time.perf_counter_ns() - start) / 1e9
    a.check_request(raw, prompt, item, model, raw["status"])
    require(raw["stages"] and raw["stages"][0]["seed"] == a.study.case_seed(17, item["id"], model.spec.key),
            "different receiver seed")
    own_in, own_out = a.study.stage_counts(rec["donor_stages"])
    ans_in, ans_out = a.study.stage_counts(raw["stages"])
    return dict(
        state="measured", correct=bool(raw["status"] == "completed" and raw["evaluation"].get("correct")),
        answer=raw["evaluation"].get("answer"), answer_status=raw["status"],
        own_generated=own_out, own_input=own_in, own_seconds=rec["donor_seconds"],
        answer_generated=ans_out, answer_input=ans_in, answer_seconds=seconds,
        generated=own_out + ans_out, seconds=rec["donor_seconds"] + seconds,
        prompt_sha=sha(prompt), receiver_raw=raw)


def report(out, jobs, handoff):
    groups = collections.defaultdict(lambda: dict(n=0, h_ok=0, c_ok=0, h_s=[], c_s=[], h_g=[], c_g=[]))
    rows = []
    for job in jobs:
        path = result_path(out, job)
        saved = read_any(path) if path.is_file() else None
        h = handoff.get((job["item"], job["receiver"], job["cap"], job["role"]))
        if not saved or not h:
            continue
        r, hr = saved["result"], h["rec"]
        if r.get("state") != "measured" or hr.get("state") != "measured":
            continue
        rows.append(dict(item=job["item"], receiver=job["receiver"], cap=job["cap"], role=job["role"],
                         handoff_correct=hr["correct"], handoff_seconds=hr["seconds"],
                         handoff_generated=hr["generated"], control_correct=r["correct"],
                         control_seconds=r["seconds"], control_generated=r["generated"],
                         own_seconds=r["own_seconds"], answer_seconds=r["answer_seconds"]))
        g = groups[(job["receiver"], job["cap"], job["role"])]
        g["n"] += 1
        g["h_ok"] += bool(hr["correct"])
        g["c_ok"] += bool(r["correct"])
        g["h_s"].append(hr["seconds"]); g["c_s"].append(r["seconds"])
        g["h_g"].append(hr["generated"]); g["c_g"].append(r["generated"])
    mean = lambda v: sum(v) / len(v) if v else None
    summary = [dict(receiver=k[0], cap=k[1], role=k[2], paired=g["n"],
                    handoff_correct=g["h_ok"], control_correct=g["c_ok"],
                    handoff_mean_generated=mean(g["h_g"]), control_mean_generated=mean(g["c_g"]),
                    handoff_mean_seconds=mean(g["h_s"]), control_mean_seconds=mean(g["c_s"]))
               for k, g in sorted(groups.items())]
    for name, table in (("items.csv", rows), ("summary.csv", summary)):
        if table:
            with (out / name).open("w", newline="", encoding="utf-8-sig") as f:
                w = csv.DictWriter(f, fieldnames=list(table[0]))
                w.writeheader()
                w.writerows(table)
    return summary


def save(out, job, result):
    path = result_path(out, job)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes(gzip.compress(json.dumps(dict(job=job, result=result, pid=os.getpid()),
                                             ensure_ascii=False).encode()))
    os.replace(tmp, path)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=("check", "run", "report"))
    p.add_argument("--root", type=Path, required=True, help="handoff-restart-20261126-v2")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--limit", type=int, default=None, help="run only the first N pending jobs")
    args = p.parse_args(argv)
    root, out = args.root.resolve(), args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    audit_dir = root / "paired-dispatch-1130-r1"
    sys.path.insert(0, str(audit_dir))
    from deployment import verify
    verify()
    import runtime_audit as a

    data, configs, _, _ = a.base.setup()
    items = {r["id"]: r for r in data["aime2025"]}
    clock_rows = load_clock(root / "aime-continuous-time-1130-v1")
    jobs, own, handoff = plan(clock_rows, a.study.other)
    (out / "plan.json").write_text(json.dumps(dict(version=VERSION, jobs=jobs), indent=1))
    available = [j for j in jobs if j["available"]]
    counts = collections.Counter((j["receiver"], j["cap"], j["role"]) for j in available)

    if args.mode == "check":
        from transformers import AutoTokenizer
        for key in a.study.MODEL_KEYS:
            spec = a.study.MODELS[key]
            tok = AutoTokenizer.from_pretrained(spec.repo, revision=spec.revision,
                                                local_files_only=True, trust_remote_code=False)
            m = SimpleNamespace(spec=spec, tokenizer=tok)
            for job in (j for j in available if j["receiver"] == key):
                text = own[(job["item"], key, job["cap"], job["role"])]["rec"]["transmitted_text"]
                budget, _, prompt = a.packet(m, items[job["item"]], "off_B", text)
                require(budget == 0, "the same-cap control must answer immediately")
                check_prompt(prompt, text)
        missing = [j for j in jobs if not j["available"]]
        print("jobs", len(jobs), "available", len(available), "missing", len(missing))
        for k, v in sorted(counts.items()):
            print(*k, v)
        return

    if args.mode == "report":
        for row in report(out, jobs, handoff):
            print(row)
        return

    with (out / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        busy = gpu_busy()
        require(not busy, "other processes are using the GPU: " + ", ".join(busy))
        pending = [j for j in available if not result_path(out, j).is_file()]
        if args.limit is not None:
            pending = pending[:args.limit]
        models = a.study.load_models(a.base.ARCHIVE, configs)
        try:
            for i, job in enumerate(pending, 1):
                result = answer(a, models, items, configs, job, own)
                save(out, job, result)
                print(i, len(pending), job["item"], job["receiver"], job["cap"], job["role"],
                      result["correct"], round(result["answer_seconds"], 2), flush=True)
        finally:
            for model in models.values():
                model.close()
        for row in report(out, jobs, handoff):
            print(row)


if __name__ == "__main__":
    main()
