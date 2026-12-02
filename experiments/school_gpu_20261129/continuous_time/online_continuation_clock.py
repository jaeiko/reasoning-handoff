"""Use the measured donor interval for the identical pre-answer AIME prefix."""
from functools import lru_cache
import time


@lru_cache(maxsize=2)
def preanswer_jobs(plan_path):
    import json
    plan = json.loads(plan_path.read_bytes())
    if plan["version"] != "aime-continuous-1":
        raise ValueError("unknown AIME timing protocol")
    jobs = {}
    for job in plan["jobs"]:
        if job["arm"] != "off_B" or job["kinds"] != ["preanswer"]:
            continue
        key = tuple(job["source_key"])
        if key in jobs:
            raise ValueError("duplicate timing job for the same AIME prefix")
        jobs[key] = job
    return jobs


def donor_interval(a, instance, item, provider, level, ref, ids, n, cut):
    model = instance.models[provider]
    cfg = instance.configs[item["dataset"]]
    seed = a.study.case_seed(17, item["id"], provider)
    receiver = a.study.other(provider)
    key = ("aime_online", "online", item["id"], 17, provider, receiver, level, "off_B", ref)
    folder = a.ROOT.parent / "aime-continuous-time-1130-v1"
    job = preanswer_jobs(folder / "all-plan.json")[key]
    expected_ids = ids[:n]
    a.require(job["available"] and job["budget"] == n and job["cut_sha"] == a.sha(cut)
              and 0 < n == len(expected_ids), "continuation selected a different donor cutoff")
    prompt = a.ctl.think_prompt(model.tokenizer, model.spec, a.question_prompt(item, 3), "")
    version = "aime-continuous-1"
    path = folder / "results" / (a.digest([version, job]) + ".json.gz")
    saved = a.past.raw_file(path) if path.is_file() else None
    if saved:
        a.require(saved["job"] == job and saved["version"] == version
                  and saved["configuration_sha256"] == a.digest(cfg), "wrong timing job or configuration")

    # A previously rejected or missing replay supplies no usable time. Only in that
    # case measure this donor again at the actual cutoff, independently of the receiver.
    if not saved or saved["state"] != "measured":
        path = a.leaf("continuation_donor_clocks", (key, n, a.sha(cut), a.digest(cfg)), ".json.gz")
        if not path.exists():
            journal = a.study.Request()
            with a.preserve(model):
                model.torch.cuda.synchronize(model.device)
                start = time.perf_counter_ns()
                output = a.ctl.thought(journal, model, item, 17, cfg, n, "", "donor_thought")
                model.torch.cuda.synchronize(model.device)
                stop = time.perf_counter_ns()
            a.require(output["output"]["ids"] == expected_ids and output["text"] == cut,
                      "new measurement produced different donor text")
            a.past.save_trial(path, dict(job=job, version=version, configuration_sha256=a.digest(cfg),
                state="measured", marks={"start": start, "donor_stop": stop},
                donor_seconds=(stop-start)/1e9, transmitted_text=cut, donor_stages=journal.active["stages"]))
        saved = a.past.raw_file(path)
    stages = saved["donor_stages"]
    marks = saved["marks"]
    seconds = (marks["donor_stop"] - marks["start"]) / 1e9
    a.require(saved["state"] == "measured" and saved["job"] == job and saved["version"] == version
              and saved["configuration_sha256"] == a.digest(cfg)
              and saved["transmitted_text"] == cut and len(stages) == 1 and stages[0]["model"] == provider
              and stages[0]["seed"] == seed and stages[0]["prompt"] == prompt
              and stages[0]["generation"]["ids"] == expected_ids
              and seconds > 0 and seconds == saved["donor_seconds"], "unmatched donor interval")
    return dict(donor_seconds=seconds, donor_clock_record=saved["record_digest"],
                donor_clock_file=str(path.relative_to(a.ROOT.parent)))
