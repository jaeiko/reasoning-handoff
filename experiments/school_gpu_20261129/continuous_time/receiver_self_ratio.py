"""Answer the same question from the receiver's own offline prefix, with reasoning closed."""
import csv
from collections import defaultdict
from statistics import mean

import offline_intervals as clock
from offline_interval_report import reproduced_clock, write_csv

VERSION = "receiver-self-ratio-v1"


def control_key(item_id, model, percent):
    return (VERSION, item_id, 17, model, percent, "off_B")


def evaluate(a, instance, item, model_key, source, n, text):
    model = instance.models[model_key]
    cfg = instance.configs[item["dataset"]]
    with a.preserve(model):
        measured = clock.fresh(a, a.study.solve, instance, item, model_key, "off_B",
                               source, n, text, receiver_key=model_key)
    budget, wrapped, prompt = a.packet(model, item, "off_B", text)
    if "receiver_raw" in measured:
        raw = measured["receiver_raw"]
    else:
        # Preserve the answer to the registered prefix even when replay differs.
        with a.preserve(model):
            raw = a.study.solve(model, item, cfg, budget, wrapped)
    a.check_request(raw, prompt, item, model, raw["status"])
    inp, out = a.study.stage_counts(raw["stages"])
    return dict(measurement=measured, receiver=raw if "receiver_raw" not in measured else None,
                receiver_prompt_sha=clock.sha(prompt), prefix_sha=clock.sha(text),
                delivered=bool(raw["stages"]), correct=bool(raw["status"] == "completed" and
                raw["evaluation"].get("correct")), answer=raw["evaluation"].get("answer"),
                generated=n + out, prefix_tokens=n, answer_tokens=out, answer_input=inp,
                original_boundary_seconds=source["token_us"][n-1]/1e6, answer_seconds=raw["seconds"])


def packet_result(a, instance, item, model, source, n, text):
    key = (VERSION,item["id"],17,model,"off_B",source["record_digest"],n,clock.sha(text))
    path = a.leaf("receiver_self_packets",key,".json.gz")
    if not path.is_file():
        result = evaluate(a,instance,item,model,source,n,text)
        a.past.save_trial(path,dict(key=list(key),result=result))
    record = a.past.raw_file(path)
    clock.check(record["key"] == list(key), "another self-control request was cached")
    result = record["result"]
    metrics = {k:v for k,v in result.items() if k not in ("measurement","receiver")}
    metrics["measurement"] = {k:v for k,v in result["measurement"].items()
                              if k not in ("receiver_raw",)}
    return dict(metrics,raw=str(path.relative_to(a.ROOT)),raw_digest=record["record_digest"])


def ensure(a, instance, item, model_key, percent, cached_only):
    key = control_key(item["id"], model_key, percent)
    target = a.leaf("receiver_self_ratios", key, ".json.gz")
    store = instance.store if instance.root == a.N else a.study.Files(
        a.N, a.base.read_json(a.N / "protocol.json")["fingerprint"])
    source = store.read("sources", a.study.source_key("offline", item, model_key, "full"))
    clock.check(source is not None, "receiver's own completed-source record is missing")
    if target.is_file():
        rec = a.past.raw_file(target)
        clock.check(rec["key"] == list(key) and rec["source"] == source["record_digest"],
                    "receiver self-control belongs to another source")
        return rec
    clock.check(not cached_only, "preceding offline phase is missing the receiver's same-ratio control")
    boundary = source["cuts"].get(str(percent), {})
    roles = {}
    decision = {"action":"no_delivery", "review":"no_packet"}
    if boundary.get("text"):
        text, n = boundary["text"], boundary["n"]
        model = instance.models[model_key]
        stage = source["stages"][0]
        ids = stage["generation"]["ids"][:n]
        decode = lambda v: model.tokenizer.decode(v, skip_special_tokens=False)
        clock.check(stage["model"] == model_key and 0 < n <= source["trace_tokens"]*percent/100
                    and len(ids) == n and decode(ids) == text
                    and source["token_us"][n-1]/1e6 == boundary["cost"]["seconds"],
                    "receiver self-control failed its source or cutoff check")
        ref = a.references().get((item["id"], model_key)) if item["dataset"] == "aime2025" else None
        decision = a.decision(text, item, a.exposure_audit, ref)
        roles["original"] = packet_result(a, instance, item, model_key, source, n, text)
        if decision["action"] == "keep":
            roles["screened"] = {"same_as":"original"}
        else:
            clock.check(decision["action"] == "cut", "unexpected self-control exposure decision")
            count, clean = a.exact_cut(ids, text, decision["cut_char"], decode)
            if clean.strip():
                roles["screened"] = packet_result(a, instance, item, model_key, source, count, clean)
    record = dict(key=list(key), source=source["record_digest"], trace_tokens=source["trace_tokens"],
                  reason=boundary.get("error") or source["stop"], decision=decision, roles=roles)
    a.past.save_trial(target, record)
    return a.past.raw_file(target)


def comparison_rows(a, trials):
    cache = {}
    for trial in trials:
        key = control_key(trial["item"], trial["receiver"], int(trial["level"]))
        if key not in cache:
            saved = a.past.raw_file(a.leaf("receiver_self_ratios", key, ".json.gz"))
            clock.check(saved["key"] == list(key), "unmatched receiver self-control")
            # Only keep metrics in memory when exporting hundreds of long traces.
            cache[key] = {}
            for role in ("original", "screened"):
                v = saved["roles"].get(role, {})
                if v.get("same_as"):
                    v = saved["roles"][v["same_as"]]
                matched_clock = v.get("measurement", {})
                cache[key][role] = dict(
                    own_record=saved["record_digest"], own_source=saved["source"],
                    own_review=saved["decision"]["review"], own_action=saved["decision"]["action"],
                    own_trace_tokens=saved["trace_tokens"], own_prefix_tokens=v.get("prefix_tokens"),
                    own_answer_tokens=v.get("answer_tokens"), own_generated=v.get("generated"),
                    own_delivered=v.get("delivered",False), own_correct=v.get("correct"),
                    own_prefix_seconds=v.get("original_boundary_seconds"), own_answer_seconds=v.get("answer_seconds"),
                    own_wall_seconds=matched_clock.get("seconds") if matched_clock.get("state") == "measured" else None)
        yield {**trial, **cache[key][trial["role"]]}


def export(a, folder, strict):
    source = folder / "offline-boundary-items.csv"
    if not source.is_file():
        return
    with source.open(encoding="utf-8-sig") as handle:
        rows = list(comparison_rows(a, csv.DictReader(handle)))
    write_csv(folder/"receiver-own-ratio-items.csv", rows)
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[k] for k in ("dataset","provider","receiver","arm","level","cohort","review","own_review"))].append(row)
    summaries = []
    for k, group in sorted(groups.items()):
        sent = [r for r in group if r["delivered"] == "True" and r["own_delivered"]]
        timed = [r for r in sent if reproduced_clock(r) and r["own_wall_seconds"] is not None]
        for label, sample, cross in (("same_delivered_items",sent,"first_run_"),
                                     ("same_continuously_timed_items",timed,"timed_run_")):
            perf = {"dataset":k[0], "provider":k[1], "receiver":k[2], "receiver_mode":k[3],
                    "level":k[4], "cohort":k[5], "handoff_review":k[6], "own_review":k[7],
                    "sample":label, "attempts":len(group), "paired":len(sample)}
            for arm, prefix in (("handoff",cross), ("own_prefix_then_answer","own_")):
                correct = sum(str(r[prefix+"correct"]).lower()=="true" for r in sample)
                times = [r["own_wall_seconds" if arm=="own_prefix_then_answer" else "timed_run_seconds"]
                         for r in sample] if label=="same_continuously_timed_items" else []
                summaries.append(dict(perf, condition=arm, correct=correct,
                    accuracy=correct/len(sample) if sample else None,
                    mean_generated=mean(float(r[prefix+"generated"]) for r in sample) if sample else None,
                    mean_wall_seconds=mean(map(float,times)) if times else None))
    write_csv(folder/"receiver-own-ratio-summary.csv", summaries)


def install(a, reports):
    prior_receive, prior_export = a.study.Study.receive, reports.export
    def receive(instance, phase, method, item, provider, level, arm, *args):
        row = prior_receive(instance, phase, method, item, provider, level, arm, *args)
        if method == "offline":
            ensure(a, instance, item, a.study.other(provider), level, cached_only=phase=="fixed_receiver_on")
        return row
    def report(phase, strict=False):
        result = prior_export(phase, strict)
        if phase in clock.PHASES:
            export(a, a.ROOT/"reports"/phase, strict)
        return result
    a.study.Study.receive, reports.export = receive, report
