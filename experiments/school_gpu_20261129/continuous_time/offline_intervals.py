"""Measure each actual offline handoff on one monotonic clock, linked to its source tokens.

The first full generation determines the percentage and has one timestamp per token.
A separate run stops the same full-generation request at the selected original token.
New receiver requests serve both the experiment and the latency measurement.
"""
from contextlib import contextmanager
from pathlib import Path
import hashlib
import time

VERSION = "offline-interval-v1"
PHASES = ("offline_timed", "fixed_receiver_on")
RATIOS = (25, 50, 75, 100)


def check(ok, message):
    if not ok:
        raise ValueError(message)


def sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sync(model):
    check(str(model.device).startswith("cuda"), "a real CUDA run is required")
    model.torch.cuda.synchronize(model.device)


@contextmanager
def stop_after(model, n):
    """Keep the offline sampling and grammar; add only a post-token stopping criterion."""
    check(type(n) is int and n > 0, "empty offline cutoff")
    inner = model.model
    original = inner.generate
    overridden = "generate" in vars(inner)

    def generate(*args, **kw):
        initial = kw["input_ids"].shape[-1]

        def reached(ids, scores, **kwargs):
            return ids.shape[-1] - initial >= n

        kw["stopping_criteria"].append(reached)
        return original(*args, **kw)

    inner.generate = generate
    try:
        yield
    finally:
        if overridden:
            inner.generate = original
        else:
            del inner.generate


def intervals(marks):
    times = [marks[k] for k in ("start", "donor_stop", "receiver_start", "end")]
    check(all(type(v) is int for v in times) and times == sorted(times), "invalid clock order")
    parts = [b - a for a, b in zip(times, times[1:])]
    check(sum(parts) == times[-1] - times[0], "clock intervals do not partition elapsed time")
    return dict(donor_seconds=parts[0] / 1e9, handoff_seconds=parts[1] / 1e9,
                receiver_seconds=parts[2] / 1e9, seconds=sum(parts) / 1e9)


def fresh(a, run_receiver, instance, item, provider, arm, source, n, expected_text, *, receiver_key=None):
    donor = instance.models[provider]
    receiver = instance.models[receiver_key if receiver_key is not None else a.study.other(provider)]
    cfg = instance.configs[item["dataset"]]
    stage = source["stages"][0]
    ids = stage["generation"]["ids"][:n]
    check(len(ids) == n and donor.tokenizer.decode(ids, skip_special_tokens=False) == expected_text,
          "offline source does not reproduce the requested text")
    check(stage["seed"] == a.study.case_seed(17, item["id"], provider) and
          stage["model"] == provider and stage["sampling"] == cfg["sampling"] and
          stage["thinking_budget"] is not None, "different offline provider configuration")
    journal = a.study.Request()
    sync(donor)
    sync(receiver)
    utc_start = time.time_ns()
    marks = {"start": time.perf_counter_ns()}
    prompt = a.ctl.think_prompt(donor.tokenizer, donor.spec, a.question_prompt(item, 3), "")
    check(prompt == stage["prompt"], "offline donor prompt changed")
    with stop_after(donor, n):
        output = a.ctl.request(journal, donor, prompt, stage["budget"], stage["seed"], cfg,
                               stage["name"], domain=a.study.answer_domain(item),
                               thinking_budget=stage["thinking_budget"])
    sync(donor)
    marks["donor_stop"] = time.perf_counter_ns()
    matched = output["ids"] == ids and output["raw_text"] == expected_text
    if not matched:
        return dict(state="different_donor_output", seconds=None, marks=marks,
                    utc_start_ns=utc_start, actual_id_digest=a.digest(output["ids"]),
                    expected_id_digest=a.digest(ids), donor_seconds=(marks["donor_stop"]-marks["start"])/1e9)
    budget, wrapped, rxprompt = a.packet(receiver, item, arm, output["raw_text"])
    marks["receiver_start"] = time.perf_counter_ns()
    raw = run_receiver(receiver, item, cfg, budget, wrapped)
    sync(receiver)
    marks["end"] = time.perf_counter_ns()
    a.check_request(raw, rxprompt, item, receiver, raw["status"])
    rxin, rxout = a.study.stage_counts(raw["stages"])
    state = "measured" if raw["stages"] else "receiver_not_dispatched"
    return dict(state=state, marks=marks, **intervals(marks), utc_start_ns=utc_start,
                source_prompt_sha=sha(prompt), source_ids_digest=a.digest(ids),
                receiver_prompt_sha=sha(rxprompt), receiver_raw=raw,
                donor_generated=n, receiver_generated=rxout, generated=n+rxout,
                input_tokens=output["input_tokens"]+rxin, correct=bool(
                    raw["status"] == "completed" and raw["evaluation"].get("correct")))


def source_for(a, instance, item, provider, ref):
    store = instance.store if instance.root == a.N else a.study.Files(
        a.N, a.base.read_json(a.N / "protocol.json")["fingerprint"])
    source = store.read("sources", a.study.source_key("offline", item, provider, "full"))
    check(source and source["record_digest"] == ref, "wrong completed offline generation")
    return source


def install(a, reports):
    if getattr(a.study.Study.receive, "_offline_intervals", False):
        return
    previous = a.study.Study.receive
    from offline_interval_report import install_report
    install_report(a, reports)

    def receive(instance, phase, method, item, provider, level, arm, boundary, full_cost, ref, reason):
        args = (instance, phase, method, item, provider, level, arm, boundary, full_cost, ref, reason)
        if method != "offline":
            return previous(*args)
        check(phase in PHASES and level in RATIOS and arm == ("off_B" if phase == PHASES[0] else "on"),
              "unexpected offline condition")
        receiver = a.study.other(provider)
        key = (phase, method, item["id"], 17, provider, receiver, level, arm, ref)
        after = a.leaf("offline_intervals", key)
        if after.is_file():
            receipt = a.past.raw_file(after)
            check(receipt["version"] == VERSION and receipt["key"] == list(key) and
                  receipt["pair_sha"] == sha(a.leaf("pairs", key).read_text()), "stale offline result")
            return previous(*args)

        old_solve = a.study.solve
        source = source_for(a, instance, item, provider, ref)
        before = a.leaf("decisions", key)
        actual = {}
        packets = {}

        def load_packets():
            if packets or not (boundary and boundary.get("text")):
                return
            raw = a.base.read_json(before)
            text, n = boundary["text"], boundary["n"]
            check(raw["key"] == list(key) and raw["original_prefix_sha"] == sha(text), "wrong decision")
            check(0 < n <= source["trace_tokens"]*level/100 and
                  source["cuts"][str(level)]["text"] == text and source["cuts"][str(level)]["n"] == n and
                  source["token_us"][n-1]/1e6 == boundary["cost"]["seconds"], "wrong recorded cutoff")
            packets["original"] = (n, text)
            d = raw["result"]
            if d["action"] == "keep":
                packets["screened"] = (n, text)
            else:
                check(d["action"] == "cut", "invalid decision for a nonempty trace")
                tok = instance.models[provider].tokenizer
                c, t = a.exact_cut(source["stages"][0]["generation"]["ids"][:n], text, d["cut_char"],
                                   lambda v: tok.decode(v, skip_special_tokens=False))
                if t.strip():
                    packets["screened"] = (c, t)

        def measure(n, text):
            # Percentages can collapse to the very same pre-answer prefix. A single
            # measured request can then serve multiple rows, including its true time.
            request_key = (VERSION, phase, item["id"], 17, provider, receiver, arm, ref, n, sha(text))
            path = a.leaf("offline_wall_raw", request_key, ".json.gz")
            if path.exists():
                record = a.past.raw_file(path)
                check(record["request_key"] == list(request_key) and record["text_sha"] == sha(text) and
                      record["version"] == VERSION and record["n"] == n, "wrong offline clock cache")
            else:
                with a.preserve(instance.models[receiver]):
                    result = fresh(a, old_solve, instance, item, provider, arm, source, n, text)
                a.past.save_trial(path, dict(version=VERSION, key=list(key), request_key=list(request_key),
                                             n=n, text_sha=sha(text),
                                             first_pass_donor_us=source["token_us"][n-1], **result))
                record = a.past.raw_file(path)
            actual[(n, text)] = (record, str(path.relative_to(a.ROOT)))
            return record

        def timed_solve(model, it, cfg, budget, prefix="", **kwargs):
            if model is not instance.models[receiver] or it["id"] != item["id"]:
                return old_solve(model, it, cfg, budget, prefix, **kwargs)
            load_packets()
            for n, text in set(packets.values()):
                want_budget, want_prefix, _ = a.packet(model, item, arm, text)
                if want_prefix == prefix and want_budget == budget:
                    record = measure(n, text)
                    if "receiver_raw" in record:
                        return record["receiver_raw"]
                    # A nonreproducible clock run must never replace the real original answer.
                    return old_solve(model, it, cfg, budget, prefix, **kwargs)
            raise ValueError("unrecognized offline receiver input")

        a.study.solve = timed_solve
        try:
            compact = previous(*args)
        finally:
            a.study.solve = old_solve
        pair_path = a.leaf("pairs", key)
        pair = a.base.read_json(pair_path)
        original = instance.store.read("results", key)
        check(pair["original_record"] == original["record_digest"] == compact["row_digest"],
              "offline result no longer matches its pair")
        load_packets()
        roles = {}
        for role, delivered in (("original", pair["original_delivered"]),
                                ("screened", pair["corrected_delivered"])):
            if not delivered:
                roles[role] = dict(state="not_delivered", seconds=None)
                continue
            n, text = packets[role]
            if role == "screened":
                check(n == pair["prefix_tokens"] and (not pair.get("cut_sha") or pair["cut_sha"] == sha(text)),
                      "replayed the wrong screened boundary")
            if (n, text) not in actual:
                measure(n, text)
            record, link = actual[n, text]
            entry = {k:record.get(k) for k in ("state", "seconds", "correct", "generated",
                                               "donor_generated", "receiver_generated", "donor_seconds",
                                               "handoff_seconds", "receiver_seconds", "input_tokens",
                                               "first_pass_donor_us")}
            entry.update(n=n, raw=link, digest=record["record_digest"], text_sha=sha(text))
            if record["state"] == "measured":
                oldraw = original["receiver_raw"]
                if role == "screened" and pair.get("receiver_file"):
                    name = Path(pair["receiver_file"])
                    old = a.past.raw_file(name if name.is_absolute() else a.ROOT / name)
                    check(old["record_digest"] == pair["receiver_record"], "wrong cached receiver")
                    oldraw = old["raw"]
                check(oldraw["stages"][0]["prompt"] == record["receiver_raw"]["stages"][0]["prompt"],
                      "replayed a different receiver prompt")
                entry["same_receiver_output"] = ([s["generation"]["ids"] for s in oldraw["stages"]] ==
                                                 [s["generation"]["ids"] for s in record["receiver_raw"]["stages"]])
            roles[role] = entry
        row = dict(version=VERSION, key=list(key), action=pair["action"], review=pair["review"],
                   original_record=pair["original_record"], pair_sha=sha(pair_path.read_text()), roles=roles)
        row["record_digest"] = a.digest(row)
        a.past.write(after, row)
        return compact

    receive._offline_intervals = True
    a.study.Study.receive = receive
