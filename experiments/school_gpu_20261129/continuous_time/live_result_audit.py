"""Read-only checks of committed school results, without running either model."""
import argparse
from collections import Counter
from datetime import datetime, timezone, timedelta
import fcntl
from importlib.util import module_from_spec, spec_from_file_location
from math import isclose
import os
from pathlib import Path
import re
from statistics import mean
import sys
import time
from types import SimpleNamespace

from activate_offline_intervals import encoded, put, read


def require(value, message):
    if not value:
        raise ValueError(message)


class WaitingForStepSource(Exception):
    """The receiver may finish while the 10-step donor is still running."""


def token_counts(stages):
    inputs = outputs = 0
    for stage in stages:
        gen = stage["generation"]
        require(gen["output_tokens"] == len(gen["ids"]), "output token count differs from emitted IDs")
        require(gen["input_tokens"] == stage["input_tokens"], "input count differs between stage and request")
        outputs += len(gen["ids"])
        inputs += gen["input_tokens"]
    return inputs, outputs


def scored(raw, item):
    """Only the final visible answer counts. Charge invalid completions to the attempted arm."""
    if raw["status"] != "completed":
        return False
    tail = raw["stages"][-1]["generation"]["text"].rsplit("</think>", 1)[-1].strip()
    pattern = r"[0-9]{1,3}" if item["dataset"] == "aime2025" else r"[A-Z]"
    match = re.fullmatch(r"<answer>\s*(" + pattern + r")\s*</answer>", tail)
    require(match is not None, "completed output lacks one valid final answer")
    normal = int if item["dataset"] == "aime2025" else str
    answer = normal(match[1])
    require(answer == normal(raw["evaluation"]["answer"]), "saved answer differs from visible output")
    right = answer == normal(item["answer"])
    require(right == raw["evaluation"]["correct"], "saved score differs from official answer")
    return right


def verify_times(row, solo=False):
    m = row["marks"]
    fields = [("receiver_seconds","receiver_start","end"), ("seconds","start","end")]
    if solo:
        require(m["start"] == m["receiver_start"], "incorrect solo start")
    else:
        fields += [("donor_seconds","start","donor_stop"), ("handoff_seconds","donor_stop","receiver_start")]
    for name, left, right in fields:
        require(type(m[left]) is int and type(m[right]) is int and m[left] <= m[right]
                and isclose(row[name], (m[right]-m[left])/1e9, rel_tol=0, abs_tol=1e-7),
                "wrong measured interval: " + name)


def offline_outcomes(key, roles):
    """Keep legitimate non-deliveries visible and flag unsuccessful clock replays."""
    outcomes = {}
    for name, row in roles.items():
        state = row["state"]
        if state == "measured" and row.get("same_receiver_output") is False:
            state = "different_receiver_output"
        require(state in ("measured", "not_delivered", "different_receiver_output",
                          "different_donor_output", "receiver_not_dispatched"), "unknown offline clock state")
        outcomes[name] = state
    return dict(key=key, outcomes=outcomes,
                status="needs_review" if any(v not in ("measured", "not_delivered")
                                             for v in outcomes.values()) else "checked")


def queue_fields(state, proc=Path("/proc")):
    alive = (proc / str(state["pid"])).is_dir()
    return dict(queue=state["state"], stage=state.get("stage"), supervisor_alive=alive,
                needs_attention=state["state"] in ("failed","incomplete") or
                (not alive and state["state"] not in ("completed","finished")))


def matched(rows, controls, cap, shared_items=None, capped=None):
    """Each row in the comparison uses the same item IDs in every condition and direction."""
    conditions = {}
    for r in rows:
        if r.get("status") != "measured":
            continue
        if r["cap"] != cap and r["arm"] != "solo":
            continue
        for role in r["roles"]:
            group = conditions.setdefault((r["receiver"], role), {})
            require(r["item"] not in group, "duplicate matched item in a condition")
            group[r["item"]] = r
    for model, items in controls.items():
        conditions[model, "direct"] = items
    roles = ("original","preanswer","solo","direct")
    if capped is not None:
        for model in controls:
            conditions[model,"capped"] = capped.get((model,cap),{})
        roles += ("capped",)
    keys = [(m, k) for m in controls for k in roles]
    ids = sorted(set.intersection(*(set(conditions.get(k, {})) for k in keys)))
    if shared_items is not None:
        ids = [i for i in ids if i in shared_items]
    table = []
    if ids:
        for model, role in keys:
            cohort = [conditions[model,role][i] for i in ids]
            row = dict(receiver=model, role=role, n=len(ids), correct=sum(r["correct"] for r in cohort))
            for field in ("donor_output","receiver_output","generated","donor_seconds","receiver_seconds","seconds"):
                row[field] = mean(r[field] for r in cohort)
            table.append(row)
    return dict(items=ids, rows=table)


def human_report(summary, comparisons):
    counts = summary["counts"]["aime"]
    lines = ["# 학교 GPU 실험 검수", "", summary["at"][:19].replace("T"," ") + " 한국 시각",
             "", f"AIME 전체 시간 검증 {counts.get('measured',0)}/{summary['planned']}회. "
             f"원본과 달라 제외한 시간 {counts.get('different_donor_output',0)}회. "
             f"검산에서 불일치한 기록 {summary['unloaded']}건.",
             "", "연구 실행 상태 " + summary["queue"] + " · 기록된 단계 " + str(summary.get("stage") or "종료"),
             "", "## AIME 온라인 즉답", "",
             "세 상한과 양방향의 이식·단독 완주·단독 즉답·동일 상한 단독 풀이를 모두 측정한 같은 문항만 비교했다. "
             "시간은 문항당 평균 초, 토큰은 두 모델이 직접 생성한 개수다. 원래 풀이에는 정답 노출이 포함된다."]
    names = {"original":"실험군 · 원래 풀이 전달","preanswer":"실험군 · 정답 직전까지 전달",
             "solo":"대조군 · 수신모델 단독(추론O) · 끝까지","direct":"대조군 · 수신모델 단독(추론X)",
             "capped":"대조군 · 수신모델 단독(추론O) · 같은 토큰 상한"}
    for cap, comparison in comparisons.items():
        lines += ["", f"### 제공 상한 {cap:,}토큰", "",
                  "| 방향 | 조건 | 정답률 | 제공 생성 | 수신 생성 | 총 생성 | 제공 초 | 수신 초 | 전체 초 |",
                  "|---|---|---|---|---|---|---|---|---|"]
        for r in comparison["rows"]:
            direction = "4B → 8B" if r["receiver"] == "qwen3_8b" else "8B → 4B"
            lines.append(f"| {direction} | {names[r['role']]} | {r['correct']}/{r['n']} "
                         f"({100*r['correct']/r['n']:.1f}%) | {r['donor_output']:,.1f} | {r['receiver_output']:,.1f} "
                         f"| {r['generated']:,.1f} | {r['donor_seconds']:.2f} | {r['receiver_seconds']:.2f} | {r['seconds']:.2f} |")
    if summary["errors"]:
        lines += ["","## 원본 재확인이 필요한 기록",""]
        lines += [f"- {p} — {v['error']}" for p,v in summary["errors"].items()]
    if "offline_outcomes" in summary:
        labels = {"measured":"측정 완료", "not_delivered":"미전달", "different_donor_output":"제공 풀이 재현 불일치",
                  "different_receiver_output":"수신 출력 재현 불일치", "receiver_not_dispatched":"수신 요청 미실행"}
        lines += ["", "## 오프라인 이식과 같은 비율의 단독 대조군", "",
                  "| 조건 | 전달문 | 측정 결과 | 건수 |", "|---|---|---|---:|"]
        for kind, group in summary["offline_outcomes"].items():
            for role, states in group.items():
                for state, count in states.items():
                    lines.append(f"| {'이식' if kind == 'offline' else '단독 대조군'} | "
                                 f"{'원래 풀이' if role == 'original' else '정답 노출 전'} | {labels[state]} | {count} |")
        for issue in summary["offline_review"]:
            lines.append(f"- {' · '.join(map(str,issue['key'][:-1] if issue['kind']=='offline' else issue['key']))} "
                         f"— {issue['role']} · {labels[issue['state']]}")
    return ("\n".join(lines)+"\n").encode("utf8")


class Audit:
    def __init__(self, root):
        self.root = root
        self.wall = root / "aime-continuous-time-1130-v1"
        sys.path.insert(0, str(root / "b-only-1130-v1"))
        import b_only_run
        self.a, _, _ = b_only_run.bind()
        datasets, self.configs, _, signature = self.a.base.setup()
        self.items = {it["id"]:it for dataset in datasets.values() for it in dataset}
        self.store = self.a.study.Files(self.a.N, signature)
        spec = spec_from_file_location("audit_clock_source", self.wall / "measure-verified-online-prefix.py")
        self.measure = module_from_spec(spec)
        spec.loader.exec_module(self.measure)
        self.jobs = {self.a.digest([self.measure.VERSION, j]): j for j in read(self.wall / "all-plan.json")["jobs"]}
        self.models = {}
        self.controls = {}
        self.capped = {}
        for m in self.a.study.MODEL_KEYS:
            direct = self.controls[m] = {}
            for item in datasets["aime2025"]:
                for cap in self.a.study.CAPS["aime2025"]:
                    solo = self.store.read("controls", ("control",item["id"],17,m,cap))
                    if solo:
                        self.seed(solo["stages"][0],item,m)
                        require(solo["stages"][0]["thinking_budget"] == cap, "wrong solo thinking budget")
                        self.capped.setdefault((m,cap),{})[item["id"]] = self.control_metrics(solo,item)
                row = self.store.read("controls", ("control",item["id"],17,m,0,"stop_instruction"))
                if row is None:
                    continue
                self.seed(row["stages"][0], item, m)
                require(row["stages"][0]["prompt"].endswith(self.a.ctl.STOP_INSTRUCTION+"\n</think>\n\n"),
                        "wrong direct baseline instruction")
                direct[item["id"]] = self.control_metrics(row,item)

    @staticmethod
    def control_metrics(row,item):
        _, out = token_counts(row["stages"])
        require(row["cost"]["output"] == out and row["cost"]["seconds"] == row["seconds"], "wrong solo cost")
        return dict(correct=scored(row,item), donor_output=0, receiver_output=out,
                    generated=out, donor_seconds=0, receiver_seconds=row["seconds"],seconds=row["seconds"])

    def seed(self, stage, item, model):
        require((stage["model"],stage["seed"]) == (model,self.a.study.case_seed(17,item["id"],model)),
                "different model or seed")

    def model(self, key):
        if key not in self.models:
            from transformers import AutoTokenizer
            spec = self.a.study.MODELS[key]
            tok = AutoTokenizer.from_pretrained(spec.repo, revision=spec.revision, local_files_only=True,
                                                trust_remote_code=False)
            self.models[key] = SimpleNamespace(spec=spec, tokenizer=tok)
        return self.models[key]

    def wall_result(self, path):
        a = self.a
        row = a.past.raw_file(path)
        job = self.jobs[path.name.split(".")[0]]
        require(row["job"] == job and row["version"] == self.measure.VERSION, "result outside original plan")
        base = dict(item=job["item"], provider=job["provider"], receiver=job["receiver"], arm=job["arm"],
                    cap=job["cap"], roles=job["kinds"], status=row["state"])
        if row["state"] != "measured":
            require(row["state"] in ("different_donor_output","no_verified_transfer") and row.get("seconds") is None,
                    "unverified measurement has elapsed time")
            return base
        item = self.items[job["item"]]
        ref = self.measure.reference(a, self.store, item, job)
        raw = row["receiver_raw"]
        stages = raw["stages"]
        require(stages and stages[0]["prompt"] == ref["prompt"], "receiver prompt differs from reference")
        self.seed(stages[0], item, job["receiver"])
        ins, rx = token_counts(stages)
        source_in, donor = token_counts(row["donor_stages"])
        if job["provider"]:
            text = row["transmitted_text"]
            require(row["donor_stages"][0]["generation"]["ids"] == ref["ids"]
                    and a.sha(text) == ref["text_sha"], "donor IDs or transmitted text changed")
            self.seed(row["donor_stages"][0], item, job["provider"])
            prompt = a.packet(self.model(job["receiver"]), item, job["arm"], text)[2]
            require(stages[0]["prompt"] == prompt and donor <= job["budget"] <= job["cap"],
                    "wrong receiver packet or donor budget")
        verify_times(row, solo=not job["provider"])
        right = scored(raw,item)
        require(row["answer_status"] == raw["status"] and row["correct"] == right and
                row["generated"] == donor + rx and row["input_tokens"] == ins + source_in, "wrong published result")
        return dict(base, correct=right, donor_output=donor, receiver_output=rx, generated=donor+rx,
                    donor_seconds=row.get("donor_seconds",0),receiver_seconds=row["receiver_seconds"],seconds=row["seconds"])

    def pair(self, path):
        a = self.a
        pair = read(path)
        key = pair["key"]
        phase, method, ident, seed, provider, receiver, level, arm, ref = key
        if arm == "off_A":
            return {"status":"historical_off_A"}
        require(seed == 17 and receiver == a.study.other(provider) and arm in ("off_B","on")
                and path == a.leaf("pairs",key), "wrong handoff identity")
        receipt = a.leaf("decisions",key)
        decision = read(receipt)
        require(decision["key"] == key and pair["decision_sha"] == a.sha(receipt.read_text()), "wrong decision receipt")
        folder = a.Q if phase in ("fixed_receiver_on","steps_receiver_on") else a.N
        original = a.past.raw_file(folder / "results" / (a.digest(key)+".json.gz"))
        require(original["key"] == key and original["record_digest"] == pair["original_record"]
                and pair["original_delivered"] == original["delivered"], "mismatched original")
        item = self.items[ident]
        text = original["prefix_text"] or ""
        require(decision["original_prefix_sha"] == a.sha(text), "decision belongs to different packet")
        if not pair["original_delivered"]:
            require(not pair["corrected_delivered"] and not pair["original_correct"], "untransmitted handoff scored")
            return dict(status="not_delivered",phase=phase)
        raw = original["receiver_raw"]
        self.seed(raw["stages"][0],item,receiver)
        require(a.packet(self.model(receiver),item,arm,text)[2] == raw["stages"][0]["prompt"], "wrong original prompt")
        require(pair["original_correct"] == scored(raw,item), "original score mismatch")
        rxin, rxout = token_counts(raw["stages"])
        src = original["source_at_boundary"]
        cost = pair["original_cost"]
        require(cost == original["cost_to_boundary"] and cost["output"] == src["output"] + rxout
                and cost["input"] == src["input"] + rxin, "wrong original boundary cost")
        source_level = {"online":level, "offline":"full", "step":10}[method]
        source = self.store.read("sources",a.study.source_key(method,item,provider,source_level))
        if source is None and method == "step":
            raise WaitingForStepSource
        require(source is not None, "missing donor")
        if method == "step":
            require(source["step_points"][str(level)]["ref"] == ref, "wrong step receipt")
            ids = source["generated"]["ids"]
        else:
            require(source["record_digest"] == ref, "wrong fixed-cut donor")
            ids = source["stages"][0]["generation"]["ids"]
        tok = self.model(provider).tokenizer
        original_n = original["prefix_tokens"]
        require(0 < original_n <= len(ids) and tok.decode(ids[:original_n],skip_special_tokens=False) == text,
                "original packet differs from emitted donor tokens")
        if method in ("offline","step"):
            require(src["output"] == original_n, "charged the wrong donor boundary")
        if pair["corrected_delivered"]:
            if pair["action"] == "keep":
                require(pair["corrected_correct"] == pair["original_correct"] and pair["generated"] == cost["output"]
                        and pair["receiver_record"] == original["record_digest"], "unchanged request results differ")
            else:
                file = a.ROOT / pair["receiver_file"]
                cut = a.past.raw_file(file)
                r = cut["raw"]
                self.seed(r["stages"][0], item, receiver)
                model = self.model(receiver)
                n = pair["prefix_tokens"]
                prefix = tok.decode(ids[:n],skip_special_tokens=False)
                require(0 < n <= original_n and text.startswith(prefix) and len(prefix) <= decision["result"]["cut_char"]
                        and a.sha(prefix) == pair["cut_sha"], "wrong screened boundary")
                require(a.packet(model,item,arm,prefix)[2] == r["stages"][0]["prompt"], "wrong screened prompt")
                require(cut["record_digest"] == pair["receiver_record"] and pair["corrected_correct"] == scored(r,item)
                        and pair["generated"] == pair["prefix_tokens"] + token_counts(r["stages"])[1],
                        "screened score or output count mismatch")
        return dict(status="checked", phase=phase, review=pair["review"])

    def offline(self, path):
        a = self.a
        receipt = a.past.raw_file(path)
        key = receipt["key"]
        require(a.sha(a.leaf("pairs",key).read_text()) == receipt["pair_sha"], "offline pair changed")
        item = self.items[key[2]]
        source = self.store.read("sources",a.study.source_key("offline",item,key[4],"full"))
        require(source["record_digest"] == key[-1], "wrong offline donor")
        ids = source["stages"][0]["generation"]["ids"]
        pair = read(a.leaf("pairs", key))
        roles = receipt["roles"]
        require(set(roles) == {"original", "screened"}, "offline comparison is missing a condition")
        first_receiver = None
        for name, role in roles.items():
            delivered = pair["original_delivered" if name == "original" else "corrected_delivered"]
            require(delivered == (role["state"] != "not_delivered"), "unmatched offline delivery")
            if role["state"] != "measured":
                require(role.get("seconds") is None or role["state"] == "receiver_not_dispatched", "invalid offline time")
                continue
            raw = a.past.raw_file(a.ROOT / role["raw"])
            n = role["n"]
            verify_times(raw)
            if name == "screened" and pair.get("receiver_file"):
                previous = a.past.raw_file(a.ROOT / pair["receiver_file"])["raw"]
            else:
                if first_receiver is None:
                    folder = a.Q if key[0] == "fixed_receiver_on" else a.N
                    first_receiver = a.past.raw_file(folder / "results" / (a.digest(key)+".json.gz"))["receiver_raw"]
                previous = first_receiver
            same = [s["generation"]["ids"] for s in previous["stages"]] == [
                s["generation"]["ids"] for s in raw["receiver_raw"]["stages"]]
            require(role["same_receiver_output"] == same, "incorrect receiver replay comparison")
            require(role["digest"] == raw["record_digest"] and 0 < n <= len(ids)
                    and role["first_pass_donor_us"] == raw["first_pass_donor_us"] == source["token_us"][n-1]
                    and raw["source_ids_digest"] == a.digest(ids[:n]), "wrong offline token boundary")
            require(a.sha(self.model(key[4]).tokenizer.decode(ids[:n],skip_special_tokens=False)) == role["text_sha"],
                    "wrong offline text")
            require(role["donor_generated"] == n and role["generated"] == n + token_counts(raw["receiver_raw"]["stages"])[1]
                    and role["seconds"] == raw["seconds"] and role["correct"] == scored(raw["receiver_raw"], item),
                    "wrong offline elapsed time, score or generated tokens")
        return dict(offline_outcomes(key, roles), phase=key[0])

    def own_ratio(self, path):
        a = self.a
        row = a.past.raw_file(path)
        version, ident, seed, model, percent, arm = key = row["key"]
        require(version == "receiver-self-ratio-v1" and seed == 17 and arm == "off_B" and percent in (25,50,75,100)
                and path == a.leaf("receiver_self_ratios", key, ".json.gz"), "wrong same-ratio control")
        item = self.items[ident]
        source = self.store.read("sources", a.study.source_key("offline", item, model, "full"))
        require(row["source"] == source["record_digest"], "unmatched control source")
        point = source["cuts"].get(str(percent), {})
        expected = {}
        tok = self.model(model).tokenizer
        if point.get("text"):
            n, text = point["n"], point["text"]
            ids = source["stages"][0]["generation"]["ids"][:n]
            require(0 < n <= source["trace_tokens"]*percent//100 and len(ids) == n and
                    tok.decode(ids,skip_special_tokens=False) == text, "wrong original self-control prefix")
            expected["original"] = (n, text)
            decision = row["decision"]
            if decision["action"] == "keep":
                expected["screened"] = (n, text)
            else:
                require(decision["action"] == "cut", "wrong control screening action")
                n, text = a.exact_cut(ids, text, decision["cut_char"], lambda v:tok.decode(v,skip_special_tokens=False))
                if text.strip():
                    expected["screened"] = (n, text)
        require(set(expected) == set(row["roles"]), "missing or unexpected control request")
        states = {name:{"state":"not_delivered"} for name in ("original", "screened")}
        for name, (n, text) in expected.items():
            entry = row["roles"][name]
            if "same_as" in entry:
                require(name == "screened" and entry["same_as"] == "original" and expected[name] == expected["original"],
                        "different control prompts share a result")
                states[name] = states["original"]
                continue
            saved = a.past.raw_file(a.ROOT / entry["raw"])
            require(saved["record_digest"] == entry["raw_digest"]
                    and saved["key"] == [version, ident, seed, model, arm, row["source"], n, a.sha(text)],
                    "unmatched control request")
            result = saved["result"]
            clock = result["measurement"]
            require(clock["state"] == entry["measurement"]["state"], "wrong control replay state")
            raw = clock.get("receiver_raw") or result["receiver"]
            if raw["stages"]:
                first = raw["stages"][0]
                self.seed(first, item, model)
                require(first["prompt"] == a.packet(self.model(model), item, arm, text)[2], "wrong control prompt")
            _, output = token_counts(raw["stages"])
            require(0 < n <= len(source["token_us"]) and entry["prefix_tokens"] == n
                    and entry["original_boundary_seconds"] == source["token_us"][n-1]/1e6
                    and entry["answer_tokens"] == output and entry["generated"] == n+output
                    and entry["correct"] == scored(raw, item), "wrong control boundary, output cost or score")
            if clock["state"] == "measured":
                verify_times(clock)
                require(clock["generated"] == entry["generated"] and clock["seconds"] == entry["measurement"]["seconds"],
                        "wrong control clock total")
            states[name] = {"state":clock["state"]}
        return offline_outcomes(key, states)


def watch(root, follow):
    dest = root / "aime-continuous-time-1130-v1" / "result-audit-live"
    dest.mkdir(exist_ok=True)
    with (dest / "watch.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        audit = Audit(root)
        cache = {}
        while True:
            records, errors, awaiting = {}, {}, []
            for name, folder, pattern, check in (
                    ("aime",audit.wall/"results","*.json.gz",audit.wall_result),
                    ("pairs",audit.a.ROOT/"pairs","*.json",audit.pair),
                    ("offline",audit.a.ROOT/"offline_intervals","*.json",audit.offline),
                    ("own_ratio",audit.a.ROOT/"receiver_self_ratios","*.json.gz",audit.own_ratio)):
                rows = records[name] = []
                for p in sorted(folder.glob(pattern)):
                    stat = p.stat()
                    stamp = (stat.st_mtime_ns,stat.st_size)
                    if p not in cache or cache[p][0] != stamp:
                        try:
                            result = check(p)
                        except WaitingForStepSource:
                            awaiting.append(str(p.relative_to(root)))
                            continue
                        except Exception as e:
                            result = {"error":str(e),"kind":type(e).__name__}
                        cache[p] = (stamp,result)
                    result = cache[p][1]
                    if "error" in result:
                        errors[str(p.relative_to(root))] = result
                        del cache[p]
                    else:
                        rows.append(result)
            kst = timezone(timedelta(hours=9))
            sta = read(root / "b-only-1130-v1" / "status.json")
            summary = dict(at=datetime.now(kst).isoformat(), pid=os.getpid(), **queue_fields(sta),
                           planned=len(audit.jobs), counts={name:dict(Counter(r["status"] for r in rows))
                           for name,rows in records.items()}, unloaded=len(errors), errors=errors,
                           waiting_for_step_source=awaiting, exclusions=[r for r in records["aime"] if r["status"] != "measured"])
            summary["offline_outcomes"] = {}
            summary["offline_review"] = []
            for kind in ("offline", "own_ratio"):
                summary["offline_outcomes"][kind] = {name:dict(Counter(r["outcomes"][name] for r in records[kind]))
                                                     for name in ("original", "screened")}
                for result in records[kind]:
                    if result["status"] == "needs_review":
                        summary["offline_review"].extend(dict(kind=kind, key=result["key"], role=name, state=state)
                            for name, state in result["outcomes"].items() if state not in ("measured", "not_delivered"))
            try:
                summary["aime_common"] = {cap:matched(records["aime"],audit.controls,cap) for cap in (8192,16384,36864)}
                shared = set.intersection(*(set(v["items"]) for v in summary["aime_common"].values()),
                                          *(set(audit.capped.get((model,cap),{})) for model in audit.controls
                                            for cap in summary["aime_common"]))
                comparisons = {cap:matched(records["aime"],audit.controls,cap,shared,audit.capped)
                               for cap in summary["aime_common"]}
            except ValueError as exc:
                summary["errors"]["matched_cohort"] = {"error":str(exc)}
                summary["unloaded"] = len(summary["errors"])
                comparisons = {}
            summary["needs_attention"] |= bool(summary["errors"] or summary["offline_review"] or summary["exclusions"])
            put(dest / "summary.json", encoded(summary))
            put(dest / "실시간 검수표.md", human_report(summary, comparisons))
            if not follow or sta["state"] in ("finished","completed","failed"):
                return
            time.sleep(45)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root",type=Path)
    parser.add_argument("--follow",action="store_true")
    args = parser.parse_args()
    watch(args.root.resolve(), args.follow)
