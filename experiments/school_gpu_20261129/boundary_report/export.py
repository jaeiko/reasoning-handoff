"""Read-only exporter for the school's immutable results. Only output files are written."""
import argparse
import csv
import fcntl
import gzip
import json
import os
import tempfile
import time
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path

from metrics import ROLES, checked, digest, fixed_metrics, judge_cross, judge_metric, metric, receiver, require, summarize


@lru_cache(maxsize=12)
def verified(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as f:
        return checked(json.load(f))


def write_csv(path, rows):
    rows = list(rows)
    with tempfile.NamedTemporaryFile("w", dir=path.parent, encoding="utf-8-sig", newline="", delete=False) as out:
        if rows:
            fields = dict.fromkeys(k for r in rows for k in r)
            writer = csv.DictWriter(out, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        temporary = out.name
    os.replace(temporary, path)


def compact_judge(raw):
    cond = raw["condition"]
    packet = raw.get("transferred_text", "")
    stages = [{"input": s["generation"]["input_tokens"], "output": s["generation"]["output_tokens"],
               "packet_in_prompt": bool(packet and packet in s["prompt"])} for s in raw.get("stages", [])]
    return {k: raw.get(k) for k in ("status", "evaluation", "cost", "source_reference", "source_cost",
                                     "observed_wall_seconds", "posthoc_exposure", "used_no_hint_fallback")} | {
        "condition": cond, "packet": packet if cond["kind"] in ("donor", "cross") else "",
        "digest": raw["record_digest"], "stage_counts": stages}


class Report:
    def __init__(self, root, out):
        self.base = root / "bidirectional-followup-integrity-v7"
        self.priority = self.base / "priority-1129"
        self.audit = root / "paired-dispatch-1130-r1"
        runs = root.parent / "reasoning-handoff" / "runs"
        self.judge = runs / "main_finishable_e6bf3f1_v6"
        self.archives = runs / "transition_reuse_a_8fbd2d07cf6d_seed17"
        self.out = out
        self.fixed = {}
        self.judge_rows = {}
        self.judge_ids = {}
        self.controls = {}

    def fixed_row(self, path):
        pair = json.loads(path.read_bytes())
        key = pair["key"]
        require(path.stem == digest(key), "pair filename does not match condition")
        phase, method, item, seed, provider, _, level, _, _ = key
        loc = self.priority if phase in ("fixed_receiver_on", "steps_receiver_on") else self.base
        raw = verified(loc / "results" / (path.stem + ".json.gz"))
        source_level = level if method == "online" else "full" if method == "offline" else 10
        src = verified(self.base / "sources" / (digest([method, item, seed, provider, source_level]) + ".json.gz"))
        cpath = self.audit / "online_clocks" / (digest(key[-1]) + ".json.gz")
        corrected = verified(self.audit / pair["receiver_file"]) if pair.get("receiver_file") else None
        return fixed_metrics(pair, (self.audit / "decisions" / path.name).read_bytes(), raw, src,
                             verified(cpath) if method == "online" and cpath.exists() else None, corrected)

    def attach_solo(self, row):
        it, ds, seed, model = (row[k] for k in ("item", "dataset", "seed", "receiver"))
        key = {"item_id": it, "dataset": ds, "seed": seed, "kind": "solo", "receiver": model,
               "receiver_budget": "full", "provider": None, "ratio": None, "donor_budget": None}
        # Match Study.add_controls: AIME online uses the archive only until the entire
        # offline phase has completed. Never mix old and new solo runs within that cohort.
        ready = self.base / "stages" / "offline_timed" / "status.json"
        fresh = row["phase"] != "aime_online" or (ready.is_file() and json.loads(ready.read_bytes())["finished"])
        if fresh:
            key = ["offline", it, seed, model, "full"]
            full = self.base / "sources" / (digest(key) + ".json.gz")
            row["solo_reference"] = "fresh_offline_solo"
        else:
            full = self.archives / ds / "records" / (digest(key) + ".json")
            row["solo_reference"] = "archived_provisional"
        ct = ["control", it, seed, model, 0]
        if row["arm"] == "off_B":
            ct.append("stop_instruction")
        refs = [("solo_full", full, key), ("solo_direct", self.base / "controls" / (digest(ct) + ".json.gz"), ct)]
        if row["method"] == "online":
            capped = ["control", it, seed, model, row["level"]]
            refs.append(("solo_capped", self.base / "controls" / (digest(capped) + ".json.gz"), capped))
        for kind, path, expected in refs:
            if path not in self.controls and path.is_file():
                raw = verified(path)
                if kind == "solo_full" and fresh:
                    require(raw["key"] == expected, "fresh standalone control mismatch")
                    c = raw["full_cost"]
                    ans = bool(raw["status"] == "completed" and raw["solo_evaluation"].get("correct"))
                    self.controls[path] = metric(ans, c["output"], c["input"], c["seconds"])
                elif kind == "solo_full":
                    require(raw["condition"] == expected, "standalone control mismatch")
                    self.controls[path] = judge_metric(raw)
                else:
                    require(raw["key"] == expected, "standalone control mismatch")
                    i, o, elapsed, correct = receiver(raw)
                    self.controls[path] = metric(correct, o, i, elapsed)
            row[kind] = self.controls.get(path)

    def refresh(self):
        pending = []
        errors = []
        for p in sorted((self.audit / "pairs").glob("*.json")):
            if p.stem not in self.fixed:
                try:
                    self.fixed[p.stem] = self.fixed_row(p)
                except FileNotFoundError:
                    # Live steps commit the full source when the donor returns.
                    pending.append(p.stem)
                except (ValueError, KeyError) as error:
                    errors.append({"record": p.stem, "reason": str(error)})
        for r in self.fixed.values():
            self.attach_solo(r)
        for p in (self.judge / "records").glob("*.json"):
            if p.stem not in self.judge_ids:
                d = compact_judge(verified(p))
                k = d["condition"]
                require(digest(k) == p.stem, "judge filename mismatch")
                self.judge_ids[p.stem] = d["digest"]
                self.judge_rows[(k["item_id"], k["seed"], k["kind"], k["receiver"])] = d
        judged = []
        for (it, seed, kind, model), raw in self.judge_rows.items():
            if kind != "cross":
                continue
            k = raw["condition"]
            donor = self.judge_rows.get((it, seed, "donor", k["provider"]))
            if donor is None:
                pending.append(raw["digest"])
                continue
            try:
                r = judge_cross(raw, donor)
            except (ValueError, KeyError) as error:
                errors.append({"record": raw["digest"], "reason": str(error)})
                continue
            for role, c in (("solo_line", "line_no_hint"), ("solo_full", "full"), ("solo_direct", "direct"), ("solo_self", "self_early")):
                v = self.judge_rows.get((it, seed, c, model))
                r[role] = judge_metric(v) if v else None
            judged.append(r)
        write_csv(self.out / "excluded-integrity-errors.csv", errors)
        fixed = list(self.fixed.values())
        write_csv(self.out / "fixed-by-exposure.csv", summarize(fixed))
        write_csv(self.out / "judge-by-exposure.csv", summarize(judged))
        matched = [r for r in judged if r["original"] and r["solo_line"] and r["solo_full"]]
        write_csv(self.out / "judge-same-items.csv", summarize(matched))
        write_csv(self.out / "item-results.csv", [
            {k: v for k, v in r.items() if k not in ROLES} | {"condition": role} | r[role]
            for r in fixed + judged for role in ROLES if r.get(role) is not None])
        status = {"utc": datetime.now(timezone.utc).isoformat(), "fixed": len(fixed), "judge_attempted": len(judged),
                  "judge_delivered": sum(r["original_delivered"] for r in judged), "pending_dependencies": pending, "excluded_integrity_errors": len(errors),
                  "reported_time": "observed through transmitted boundary plus receiver; single-clock results in separate timing directory"}
        tmp = self.out / ".status.tmp"
        tmp.write_text(json.dumps(status, ensure_ascii=False), encoding="utf8")
        os.replace(tmp, self.out / "status.json")
        return status

    def fingerprint(self):
        # File counts suffice for the school's immutable records. Missing dependencies are retried separately.
        roots = (self.audit / "pairs", self.base / "sources", self.base / "controls", self.judge / "records",
                 self.audit / "online_clocks", self.base / "stages" / "offline_timed" / "status.json")
        return tuple(p.stat().st_mtime_ns if p.exists() else None for p in roots)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--follow", action="store_true", help="Refresh as committed records arrive")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    report = Report(args.root, args.output)
    with (args.output / ".report.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        previous = None
        pending = False
        while True:
            before = report.fingerprint()
            if before != previous or pending:
                status = report.refresh()
                print(json.dumps(status, ensure_ascii=False), flush=True)
                pending = bool(status["pending_dependencies"])
                previous = before
            if not args.follow:
                break
            if (report.judge / "complete.json").exists() and not pending:
                # Reconcile once after completion so concurrently published final rows are included.
                report.refresh()
                break
            time.sleep(60)


if __name__ == "__main__":
    main()
