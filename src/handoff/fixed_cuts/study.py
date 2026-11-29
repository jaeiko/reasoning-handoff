"""Measure both participants on the same question and keep the original request records."""

import contextlib
import gzip
import json
import os
import tempfile
import time
from collections import defaultdict
from pathlib import Path
from statistics import mean

from .. import controlled as ctl
from ..backend import ContextBudgetError
from ..core import atomic_json, cut_trace, digest
from ..prefix_budget import NoUsablePrefixError
from .timing import TokenClock, observe
from .reporting import csv_write, arithmetic_disagreements
from .exposure import exposure_audit

MODEL_KEYS = ("qwen3_4b", "qwen3_8b")
DATA = ("aime2025", "mmlupro")
CAPS = {"aime2025": (8192, 16384, 36864), "mmlupro": (256, 512, 1024)}
RATIOS = (25, 50, 75, 100)
OFF = ("off_A", "off_B")


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def other(key):
    return MODEL_KEYS[1] if key == MODEL_KEYS[0] else MODEL_KEYS[0]


class Request:
    """The pinned solver writes an in-memory stage journal. The caller commits each result atomically."""

    backend = "transformers"

    def __init__(self):
        self.active = {"stages": [], "quality_flags": [], "observations": [], "pending_stage": None}

    def checkpoint(self):
        pass


class Files:
    def __init__(self, root, fingerprint):
        self.root, self.fingerprint = root, fingerprint

    def path(self, role, key):
        return self.root / role / (digest(key) + ".json.gz")

    def read(self, role, key):
        path = self.path(role, key)
        if not path.exists():
            return None
        with gzip.open(path, "rt", encoding="utf8") as f:
            row = json.load(f)
        sig = row.pop("record_digest")
        require(
            row["key"] == list(key) and row["protocol"] == self.fingerprint and digest(row) == sig,
            "raw record or dependencies changed: " + str(key),
        )
        return row | {"record_digest": sig}

    def save(self, role, key, data):
        row = json.loads(
            json.dumps(dict(data, key=list(key), protocol=self.fingerprint), ensure_ascii=False)
        )
        row["record_digest"] = digest(row)
        path = self.path(role, key)
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(prefix=".writing-", dir=path.parent, delete=False) as tmp:
            name = tmp.name
        try:
            with gzip.open(name, "wt", encoding="utf8", compresslevel=2) as f:
                json.dump(row, f, ensure_ascii=False, separators=(",", ":"))
            with open(name, "rb") as f:
                os.fsync(f.fileno())
            os.replace(name, path)
        finally:
            Path(name).unlink(missing_ok=True)
        return row


def solve(model, item, cfg, budget, prefix="", clock=None):
    request = Request()
    start = time.perf_counter()
    try:
        with observe(model, clock) if clock else contextlib.nullcontext():
            evaluation = ctl.solve(request, model, item, 17, cfg, budget, prefix)
    except (ContextBudgetError, ctl.Unavailable) as e:
        if request.active["pending_stage"] is not None:
            raise RuntimeError(
                "Receiver request did not return its metrics. Resume this case after correcting the failure."
            ) from e
        return dict(
            status="unavailable",
            cause=str(e),
            stages=request.active["stages"],
            evaluation={},
            flags=request.active["quality_flags"],
            seconds=time.perf_counter() - start,
            additional_trace=None,
            observations=request.active["observations"],
        )
    trace = request.active.get("receiver_thought")
    return dict(
        status="quality_failure" if request.active["quality_flags"] else "completed",
        evaluation=evaluation,
        answer_evaluation=request.active.get("answer_evaluation"),
        stages=request.active["stages"],
        flags=request.active["quality_flags"],
        observations=request.active["observations"],
        seconds=time.perf_counter() - start,
        additional_trace=trace,
    )


def stage_counts(stages):
    gens = [s["generation"] for s in stages]
    return sum(v["input_tokens"] for v in gens), sum(v["output_tokens"] for v in gens)


def cost(inp, out, seconds):
    return dict(input=inp, output=out, total=inp + out, seconds=seconds)


def combined(a, b):
    return cost(a["input"] + b["input"], a["output"] + b["output"], a["seconds"] + b["seconds"])


def source_key(method, item, provider, level):
    return (method, item["id"], 17, provider, level)


class Study:
    def __init__(self, root, configs, fingerprint, models):
        self.root = root
        self.configs = configs
        self.store = Files(root, fingerprint)
        self.models = models

    def notify(self, **kwargs):
        atomic_json(self.root / "activity.json", dict(time=ctl.now(), **kwargs))

    def baseline(self, item, model, budget, *, transition=False):
        key = ("control", item["id"], 17, model, budget)
        if transition:
            require(budget == 0, "transition instruction requires an immediate answer")
            key = (*key, "stop_instruction")
        old = self.store.read("controls", key)
        if old:
            return old
        self.notify(task="control", item=item["id"], model=model, budget=budget)
        result = solve(
            self.models[model],
            item,
            self.configs[item["dataset"]],
            budget,
            ctl.STOP_INSTRUCTION if transition else "",
        )
        inp, out = stage_counts(result["stages"])
        return self.store.save(
            "controls", key, {**result, "cost": cost(inp, out, result["seconds"])}
        )

    def source(self, item, provider, method, level):
        key = source_key(method, item, provider, level)
        old = self.store.read("sources", key)
        if old:
            return old
        self.notify(task="source", method=method, item=item["id"], provider=provider, cut=level)
        model = self.models[provider]
        cfg = self.configs[item["dataset"]]
        cuts = {}
        if method == "online":
            j = Request()
            start = time.perf_counter()
            try:
                t = ctl.thought(j, model, item, 17, cfg, level, "", "donor_thought")
                ids = t["ids"]
                why = t["termination"] if ids else "empty_donor_trace"
                if ids:
                    require(
                        t["output"]["ids"][:len(ids)] == ids
                        and t["text"] == model.tokenizer.decode(ids, skip_special_tokens=False),
                        "Online donor trace differs from original output",
                    )
                    cut = cut_trace(ids, model.tokenizer, 1.0, "token")
                    cuts[str(level)] = dict(text=cut["text"], n=cut["tokens"])
            except (ContextBudgetError, ctl.Unavailable, NoUsablePrefixError) as error:
                if j.active["pending_stage"] is not None:
                    raise RuntimeError(
                        "Donor request did not return its metrics. Resume this case after correcting the failure."
                    ) from error
                why = "source_unavailable: " + str(error)
            seconds = time.perf_counter() - start
            inp, out = stage_counts(j.active["stages"])
            fullcost = cost(inp, out, seconds)
            for boundary in cuts.values():
                boundary["cost"] = fullcost
            row = dict(stages=j.active["stages"], cuts=cuts, full_cost=fullcost, stop=why)
        elif method == "offline":
            clock = TokenClock(model)
            res = solve(model, item, cfg, "full", clock=clock)
            inp, out = stage_counts(res["stages"])
            require(
                len(clock.ticks_us) == out
                and all(a <= b for a, b in zip(clock.ticks_us, clock.ticks_us[1:])),
                "per-token clock not contiguous or monotone",
            )
            tr = res["additional_trace"] or {}
            why = tr.get("termination", res.get("cause", "no_trace"))
            ids = tr.get("ids", [])
            if tr.get("natural_close") and ids and tr.get("text", "").strip():
                raw = res["stages"][0]["generation"]["ids"]
                require(
                    raw[: len(ids)] == ids
                    and tr["text"] == model.tokenizer.decode(ids, skip_special_tokens=False),
                    "Qwen trace is not the exact original token prefix",
                )
                for pct in RATIOS:
                    try:
                        cut = cut_trace(ids, model.tokenizer, pct / 100, "sentence_budget")
                    except NoUsablePrefixError as error:
                        cuts[str(pct)] = {"error": str(error)}
                        continue
                    n = cut["tokens"]
                    require(
                        0 < n <= len(ids) * pct / 100
                        and cut["token_ids"] == raw[:n]
                        and cut["text"] == model.tokenizer.decode(raw[:n], skip_special_tokens=False),
                        "inexact offline cut",
                    )
                    cuts[str(pct)] = dict(
                        text=cut["text"],
                        n=n,
                        boundary_fallback=cut.get("boundary_fallback"),
                        cost=cost(inp, n, clock.ticks_us[n - 1] / 1e6),
                    )
            row = dict(
                stages=res["stages"],
                cuts=cuts,
                full_cost=cost(inp, out, res["seconds"]),
                stop=why,
                token_us=clock.ticks_us,
                solo_evaluation=res["evaluation"],
                status=res["status"],
                answer_evaluation=res.get("answer_evaluation"),
                flags=res["flags"],
                trace_tokens=len(ids),
                timing_scope="synchronized cumulative request time through each emitted token",
            )
        else:
            raise ValueError(method)
        return self.store.save("sources", key, row)

    def receive(
        self,
        phase,
        method,
        item,
        provider,
        level,
        arm,
        boundary,
        full_source_cost,
        source_ref,
        reason,
    ):
        receiver = other(provider)
        key = (phase, method, item["id"], 17, provider, receiver, level, arm, source_ref)
        old = self.store.read("results", key)
        if old:
            return self.compact(old)
        ok = bool(boundary and boundary.get("text"))
        src = boundary["cost"] if ok else full_source_cost
        self.notify(
            task="receive",
            phase=phase,
            method=method,
            item=item["id"],
            provider=provider,
            level=level,
            arm=arm,
        )
        pred = None
        exposure = None
        if ok:
            text = boundary["text"]
            if arm == "on":
                prefix = text
                budget = "full"
            else:
                mode = "stop_instruction" if arm == "off_B" else "tag_only"
                prefix = ctl.receiver_prefix(
                    {"kind": "online", "receiver_budget": 0, "answer_transition": mode}, text
                )
                budget = 0
            res = solve(self.models[receiver], item, self.configs[item["dataset"]], budget, prefix)
            if res["stages"]:
                s = res["stages"][0]
                prompt = s["prompt"]
                require(
                    ("<think>\n" + prefix + "\n" in prompt)
                    and (
                        prompt.endswith("<think>\n" + prefix + "\n")
                        if budget
                        else prompt.endswith("\n</think>\n\n")
                    ),
                    "receiver template did not preserve the supplied prefix and thinking mode",
                )
                exposure = exposure_audit(text, item["answer"], item["kind"])
            pred = res["evaluation"].get("answer")
            inp, out = stage_counts(res["stages"])
            rx = cost(inp, out, res["seconds"])
            status = res["status"]
            event = (
                "receiver_context_or_format_failure"
                if status != "completed"
                else "receiver_correct"
                if res["evaluation"].get("correct")
                else "incorrect_answer_mechanism_unresolved"
            )
        else:
            res = None
            status = "not_delivered"
            event = (boundary or {}).get("error") or reason or "no_usable_boundary"
            rx = cost(0, 0, 0)
        visible_or_added = (res.get("additional_trace") or {}).get("text", "") if res else ""
        math_errors = arithmetic_disagreements(visible_or_added)
        if math_errors and event == "incorrect_answer_mechanism_unresolved":
            event = "explicit_integer_equality_disagreement_in_receiver_output"
        row = dict(
            phase=phase,
            method=method,
            dataset=item["dataset"],
            item=item["id"],
            seed=17,
            provider=provider,
            receiver=receiver,
            level=level,
            arm=arm,
            source_ref=source_ref,
            prefix_prepared=ok,
            delivered=bool(ok and res and res["stages"]),
            status=status,
            source_stop=reason,
            source_full=full_source_cost,
            source_at_boundary=src,
            receiver_cost=rx,
            cost_to_boundary=combined(src, rx),
            cost_including_full_donor=combined(full_source_cost, rx),
            prefix_tokens=boundary.get("n") if ok else 0,
            prefix_text=boundary["text"] if ok else None,
            predicted=pred,
            official_answer=item["answer"],
            correct=bool(res and status == "completed" and res["evaluation"].get("correct")),
            receiver_raw=res,
            observed=event,
            exposure=exposure,
            arithmetic_evidence=math_errors,
            internal_cause=None,
        )
        return self.compact(self.store.save("results", key, row))

    @staticmethod
    def compact(row):
        whole = row["cost_including_full_donor"]
        return {
            k: row[k]
            for k in (
                "phase",
                "method",
                "dataset",
                "item",
                "seed",
                "provider",
                "receiver",
                "level",
                "arm",
                "delivered",
                "status",
                "correct",
                "predicted",
                "observed",
                "prefix_tokens",
                "source_ref",
            )
        } | {
            "row_digest": row["record_digest"],
            "raw_file": digest(row["key"]) + ".json.gz",
            "tokens": row["cost_to_boundary"]["total"],
            "seconds": row["cost_to_boundary"]["seconds"],
            "input": row["cost_to_boundary"]["input"],
            "output": row["cost_to_boundary"]["output"],
            "physical_full_tokens": whole["total"] if whole else None,
            "physical_full_seconds": whole["seconds"] if whole else None,
            "answer_exposure_candidate": bool(
                (row["exposure"] or {}).get("gold_selection_candidate")
            ),
            "gold_surface_flag": bool((row["exposure"] or {}).get("gold_surface_match")),
        }

    def standard_rows(self, phase, method, item, provider, levels, arms):
        out = []
        for level in levels:
            source = self.source(item, provider, method, level if method == "online" else "full")
            for arm in arms:
                out.append(
                    self.receive(
                        phase,
                        method,
                        item,
                        provider,
                        level,
                        arm,
                        source["cuts"].get(str(level)),
                        source["full_cost"],
                        source["record_digest"],
                        source["stop"],
                    )
                )
        return out

    def solo_full(self, item, model):
        key = source_key("offline", item, model, "full")
        raw = self.store.read("sources", key)
        require(raw is not None, "Missing paired full-solo measurement")
        return self.solo_fields(raw, raw["solo_evaluation"], raw["full_cost"])

    @staticmethod
    def solo_fields(raw, evaluation, charged):
        return dict(
            correct=bool(raw["status"] == "completed" and evaluation.get("correct")),
            status=raw["status"],
            raw=raw["record_digest"],
            seconds=charged["seconds"],
            tokens=charged["total"],
        )

    def add_controls(self, rows, item):
        full = {m: self.solo_full(item, m) for m in MODEL_KEYS}
        direct, capped = {}, {}
        for row in rows:
            receiver, provider = row["receiver"], row["provider"]
            require(
                row["item"] == item["id"]
                and row["seed"] == 17
                and provider in MODEL_KEYS
                and receiver == other(provider),
                "incorrect matched item, seed or model roles",
            )
            transition = row["arm"] == "off_B"
            row.update(
                solo_off_transition="stop_instruction" if transition else "tag_only",
                solo_full_origin="fresh_offline_solo",
            )
            for label, model in (("", receiver), ("provider_", provider)):
                key = (model, transition)
                if key not in direct:
                    raw = self.baseline(item, model, 0, transition=transition)
                    direct[key] = self.solo_fields(raw, raw["evaluation"], raw["cost"])
                row.update({label + "solo_full_" + k: v for k, v in full[model].items()})
                row.update({label + "solo_off_" + k: v for k, v in direct[key].items()})
            if row["method"] == "online":
                key = (receiver, row["level"])
                if key not in capped:
                    raw = self.baseline(item, receiver, row["level"])
                    capped[key] = self.solo_fields(raw, raw["evaluation"], raw["cost"])
                row.update({"solo_budget_" + k: v for k, v in capped[key].items()})
            else:
                for field in ("correct", "status", "raw", "seconds", "tokens"):
                    row["solo_budget_" + field] = None
        return rows

    def write_progress(self, base, rows, finished=False, error=None):
        groups = defaultdict(list)
        for r in rows:
            groups[
                r["dataset"], r["provider"], r["receiver"], r["method"], r["level"], r["arm"]
            ].append(r)
        summary = []
        for k, vs in sorted(groups.items()):
            sent = [r for r in vs if r["delivered"]]
            valid = [r for r in sent if r["status"] == "completed"]

            def average(s, field):
                return mean(r[field] for r in s) if s else None

            summary.append(
                dict(
                    dataset=k[0],
                    provider=k[1],
                    receiver=k[2],
                    method=k[3],
                    cut=k[4],
                    arm=k[5],
                    n=len(vs),
                    delivered=len(sent),
                    valid=len(valid),
                    correct_all=sum(r["correct"] for r in vs),
                    solo_full_origin=vs[0]["solo_full_origin"],
                    solo_off_transition=vs[0]["solo_off_transition"],
                    correct_delivered=sum(r["correct"] for r in sent),
                    correct_valid=sum(r["correct"] for r in valid),
                    solo_off_same_delivered=sum(r["solo_off_correct"] for r in sent),
                    solo_full_same_delivered=sum(r["solo_full_correct"] for r in sent),
                    solo_budget_same_delivered=sum(r["solo_budget_correct"] for r in sent)
                    if k[3] == "online"
                    else None,
                    mean_tokens_all=average(vs, "tokens"),
                    mean_seconds_all=average(vs, "seconds"),
                    mean_tokens_sent=average(sent, "tokens"),
                    mean_seconds_sent=average(sent, "seconds"),
                    full_source_pipeline_tokens=average(vs, "physical_full_tokens"),
                    full_source_pipeline_seconds=average(vs, "physical_full_seconds"),
                    solo_full_same_tokens=average(sent, "solo_full_tokens"),
                    solo_full_same_seconds=average(sent, "solo_full_seconds"),
                    solo_off_same_tokens=average(sent, "solo_off_tokens"),
                    solo_off_same_seconds=average(sent, "solo_off_seconds"),
                    exposure_candidate_sent=sum(r["answer_exposure_candidate"] for r in sent),
                    gold_surface_sent=sum(r["gold_surface_flag"] for r in sent),
                )
            )
            require(
                len({(r["solo_full_origin"], r["solo_off_transition"]) for r in vs}) == 1,
                "inconsistent matched solo settings in the same group",
            )
            for role in ("solo_full", "solo_off", "provider_solo_full", "provider_solo_off"):
                for scope, subset in (("all", vs), ("delivered", sent)):
                    for metric in ("correct", "seconds", "tokens"):
                        values = [r[role + "_" + metric] for r in subset]
                        value = (
                            sum(values)
                            if metric == "correct"
                            else (mean(values) if values else None)
                        )
                        summary[-1][role + "_" + metric + "_" + scope] = value
        csv_write(base / "paired-results.csv", rows)
        csv_write(base / "summary.csv", summary)
        scopes = [
            {**{key: group[key] for key in ("dataset", "provider", "receiver", "method", "cut", "arm",
                                             "delivered", "valid")}, "attempted": group["n"]}
            for group in summary
        ]
        if error is not None:
            state = "failed"
        elif not finished:
            state = "running"
        elif not scopes or any(scope["valid"] == 0 for scope in scopes):
            state = "incomplete"
        else:
            state = "completed"
        status = dict(
            state=state, finished=state == "completed", all_attempts_recorded=finished,
            rows=len(rows), groups=len(groups), coverage=scopes, at=ctl.now(),
        )
        if error is not None:
            status["error"] = {"type": type(error).__name__, "message": str(error)}
            activity = self.root / "activity.json"
            if activity.exists():
                status["error"]["activity"] = json.loads(activity.read_text(encoding="utf8"))
        atomic_json(base / "status.json", status)
        return status
