"""Cumulative cost at the actual transmitted boundary, with explicit exposure cohorts."""
import hashlib
import json
import math
from collections import defaultdict
from statistics import mean


def sha(data):
    return hashlib.sha256(data).hexdigest()


def digest(obj):
    return sha(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode())


def require(condition, message):
    if not condition:
        raise ValueError(message)


def checked(obj):
    require(digest({k: v for k, v in obj.items() if k != "record_digest"}) == obj["record_digest"],
            "record digest mismatch")
    return obj


def elapsed(ticks, n, whole=None):
    if ticks is not None:
        require(0 < n <= len(ticks) and ticks[n-1] >= 0, "no tick at this prefix")
        return ticks[n-1] / 1e6
    # At the exact request endpoint its observed duration is usable. A natural
    # closing tag or a dropped token puts the transmitted prefix BEFORE that endpoint.
    if whole and n == whole["output"]:
        return whole["seconds"]
    return None


def receiver(raw):
    stages = raw["stages"]
    generations = [s["generation"] for s in stages]
    require(all(g["output_tokens"] == len(g["ids"]) for g in generations), "receiver token mismatch")
    return (sum(g["input_tokens"] for g in generations), sum(g["output_tokens"] for g in generations),
            raw["seconds"], bool(raw["status"] == "completed" and raw["evaluation"].get("correct")))


def metric(correct, n, read, seconds):
    require(type(correct) is bool and type(n) is int and n >= 0, "invalid answer or output count")
    require(seconds is None or math.isfinite(seconds) and seconds >= 0, "invalid elapsed time")
    return dict(correct=correct, generated=n, read=read, seconds=seconds)


def add_receiver(n, donor_input, donor_seconds, rx):
    inp, out, seconds, correct = receiver(rx)
    return metric(correct, n + out, donor_input + inp, None if donor_seconds is None else donor_seconds + seconds)


def fixed_metrics(pair, receipt_bytes, raw, source, clock, cut_request):
    key = pair["key"]
    phase, method, item, seed, provider, receiving, level, arm, ref = key
    decision = json.loads(receipt_bytes)
    label = decision["result"]
    require(sha(receipt_bytes) == pair["decision_sha"] and key == decision["key"] == raw["key"]
            and raw["record_digest"] == pair["original_record"], "wrong original or review")
    require(pair["action"] == label["action"] and pair["review"] == label["review"]
            and decision["original_prefix_sha"] == sha((raw["prefix_text"] or "").encode()), "changed exposure decision")
    require((raw["correct"], raw["delivered"]) == (pair["original_correct"], pair["original_delivered"]),
            "original evaluation changed")
    request_level = level if method == "online" else "full" if method == "offline" else 10
    require(source["key"] == [method, item, seed, provider, request_level], "source identity mismatch")
    expected_review = label["review"] == "verified_original_trace"
    delivered = raw["delivered"]
    if not delivered:
        exposure = "미전달"
    elif expected_review:
        exposure = "노출 확인" if label["action"] == "cut" else "비노출 확인"
    else:
        exposure = "자동 후보·검수 전" if label["action"] == "cut" else "자동 미검출·검수 전"
    row = dict(phase=phase, method=method, dataset=raw["dataset"], item=item, seed=seed, provider=provider,
               receiver=receiving, level=level, arm=arm, original_exposure=exposure, original_record=raw["record_digest"],
               original_delivered=delivered, cut_delivered=pair["corrected_delivered"], original=None, cut=None)
    row["cut_exposure"] = ("미전달" if not pair["corrected_delivered"] else "비노출 확인" if expected_review
                           else "자동 절단·검수 전" if label["action"] == "cut" else "자동 미검출·검수 전")
    if method == "step":
        p = source["step_points"].get(str(level))
        if raw["prefix_prepared"]:
            require(p and p["ref"] == ref and digest(source["generated"]["ids"][:p["n"]]) == p["ids_hash"],
                    "wrong step")
    else:
        require(source["record_digest"] == ref, "wrong provider generation")
        p = source["cuts"].get(str(level))
    if not delivered:
        require(not pair["corrected_delivered"], "a correction needs an original packet")
        return row
    n = raw["prefix_tokens"]
    boundary = raw["source_at_boundary"]
    require(n > 0 and p["n"] == n and p["cost"] == boundary, "wrong boundary count/cost")
    if method == "offline":
        require(n <= source["trace_tokens"] * level // 100, "offline cut exceeds the requested percentage")
    if method == "online":
        require(n <= level and n <= source["full_cost"]["output"], "online cut exceeds actual output or token cap")
    if method != "step":
        require(p["text"] == raw["prefix_text"], "wrong prefix")
    ticks = source.get("token_us")
    if clock is not None:
        require(method == "online" and clock["key"] == source["key"] and clock["source"] == ref, "wrong token clock")
        ticks = clock["ticks_us"]
    if ticks is not None:
        require(len(ticks) == source["full_cost"]["output"] and all(a <= b for a, b in zip(ticks, ticks[1:])),
                "incomplete or non-monotonic token timestamps")
    whole = source["full_cost"] if method == "online" else None
    t = elapsed(ticks, n, whole)
    if method != "online":
        require(t is not None and math.isclose(t, boundary["seconds"], abs_tol=1.1e-6) and n == boundary["output"],
                "full donor or wrong timestamp charged to prefix")
    original_rx = raw["receiver_raw"]
    require(raw["prefix_text"] in original_rx["stages"][0]["prompt"], "original packet absent from receiver request")
    # A fixed-token online sender actually runs to its cap or natural closure.
    # The closing token and an incomplete final character can be emitted without
    # appearing in the receiver prompt. Earlier offline and step cuts still charge n.
    row["original_transmitted_donor_tokens"] = n
    if method == "online":
        row["original"] = add_receiver(whole["output"], boundary["input"], whole["seconds"], original_rx)
    else:
        row["original"] = add_receiver(n, boundary["input"], t, original_rx)
    require(row["original"]["correct"] == raw["correct"], "original score mismatch")
    if not pair["corrected_delivered"]:
        return row
    if pair["action"] == "keep":
        require(pair["receiver_record"] == raw["record_digest"] and pair["corrected_correct"] == raw["correct"],
                "kept request changed")
        row["cut"] = row["original"]
        return row
    require(pair["action"] == "cut" and cut_request["record_digest"] == pair["receiver_record"]
            and (item, seed, provider, receiving, arm) == tuple(cut_request[k] for k in
            ("item", "seed", "provider", "receiver", "arm")), "wrong corrected receiver")
    cn = pair["prefix_tokens"]
    require(0 < cn <= n and label["cut_char"] is not None, "trimmed position outside original")
    cut_rx = cut_request["raw"]
    original_prompt = original_rx["stages"][0]["prompt"]
    prompt = cut_rx["stages"][0]["prompt"]
    prefix, known, suffix = original_prompt.rpartition(raw["prefix_text"])
    require(known and prompt.startswith(prefix), "changed receiver template")
    body = prompt[len(prefix):]
    limit = raw["prefix_text"][:label["cut_char"]]
    cut_text = cut_request.get("cut_text")
    if cut_text is None:
        common = next((i for i, (a, b) in enumerate(zip(limit, body)) if a != b), min(len(limit), len(body)))
        cut_text = limit[:common]
        # The Qwen wrapper supplies a newline when it is absent after the trace.
        while cut_text and cut_text[-1].isspace() and sha(cut_text.encode()) != pair["cut_sha"]:
            cut_text = cut_text[:-1]
    require(bool(cut_text.strip()) and limit.startswith(cut_text) and body.startswith(cut_text)
            and body[len(cut_text):].lstrip("\n") == suffix.lstrip("\n")
            and sha(cut_text.encode()) == pair["cut_sha"], "trimmed packet differs from receiver prompt")
    row["cut"] = add_receiver(cn, boundary["input"], elapsed(ticks, cn, whole), cut_rx)
    m = row["cut"]
    require((m["generated"], m["read"], m["correct"]) == (pair["generated"], pair["input"], pair["corrected_correct"]),
            "trimmed result differs from actual output")
    if pair.get("timing") == "measured_token_timestamp_plus_receiver":
        require(m["seconds"] is not None and math.isclose(m["seconds"], pair["seconds"], abs_tol=1.1e-6),
                "wrong trimmed timestamp")
    return row


def judge_metric(row):
    c = row["cost"]
    return metric(bool(row["status"] == "completed" and row["evaluation"].get("correct")), c["output_tokens"],
                  c["input_tokens"], c["observed_pipeline_seconds"])


def judge_cross(row, donor):
    c = row["condition"]
    text = row["packet"]
    link = row["source_reference"]
    require(link["record_digest"] == donor["digest"] and link["condition"] == donor["condition"]
            and row["source_cost"] == donor["cost"] and text == donor["packet"], "wrong judge source")
    stages = row["stage_counts"]
    require(bool(text) != row["used_no_hint_fallback"] and (not text or any(s["packet_in_prompt"] for s in stages)),
            "judge packet not sent")
    result = dict(phase="resume_judge", method="judge", dataset=c["dataset"], item=c["item_id"], seed=c["seed"],
                  provider=c["provider"], receiver=c["receiver"], level="판정기 중단", arm="off_one_line",
                  original_record=row["digest"], original_delivered=bool(text), cut_delivered=None, original=None,
                  original_exposure="미전달" if not text else (
                      "자동 후보·검수 전" if row["posthoc_exposure"] else "자동 미검출·검수 전"))
    if not text:
        return result
    m = judge_metric(row)
    require(m["generated"] == donor["cost"]["output_tokens"] + sum(s["output"] for s in stages)
            and m["read"] == donor["cost"]["input_tokens"] + sum(s["input"] for s in stages)
            and math.isclose(m["seconds"], donor["cost"]["observed_pipeline_seconds"] + row["observed_wall_seconds"]),
            "judge source cost differs from stopped provider plus actual receiver")
    result["original"] = m
    return result


DIMENSIONS = ("phase", "method", "dataset", "provider", "receiver", "level", "arm")
ROLES = ("original", "cut", "solo_full", "solo_direct", "solo_capped", "solo_line", "solo_self")


def summarize(items):
    groups = defaultdict(list)
    for r in items:
        dims = tuple(r[k] for k in DIMENSIONS)
        groups[dims + (r["original_exposure"],)].append(r)
        groups[dims + ("전체",)].append(r)
    rows = []
    for key, group in sorted(groups.items()):
        for role in ROLES:
            if not any(role in r for r in group):
                continue
            # Controls must refer to identical items; use separate matched tables for differing coverage.
            eligible = [r for r in group if r["original_delivered"] and
                        (r["cut_delivered"] is not False or role == "original")]
            values = [r[role] for r in eligible if r.get(role) is not None]
            timed = [v["seconds"] for v in values if v["seconds"] is not None]
            rows.append(dict(zip(DIMENSIONS + ("original_exposure",), key)) |
                        dict(condition=role, attempts=len(group), delivered=len(eligible), measured=len(values),
                             correct=sum(v["correct"] for v in values), generated=mean(v["generated"] for v in values) if values else None,
                             read=mean(v["read"] for v in values) if values and all(v["read"] is not None for v in values) else None,
                             timed=len(timed), seconds=mean(timed) if timed and len(timed) == len(eligible) == len(values) else None))
    return rows
