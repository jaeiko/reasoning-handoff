"""Expose original, originally clean, and re-cut results with matched control populations."""
import csv
import os
import tempfile
from collections import defaultdict
from statistics import mean


def reproduced_clock(row):
    # Archive reads use booleans; the same per-item record is also exported as CSV.
    same = row.get("same_receiver_output")
    return row["clock_state"] == "measured" and (same is True or same == "True")


def cohorts(action, review):
    tag = "reviewed" if review == "verified_original_trace" else "screen_only"
    groups = [("all_original", "original"), ("screened_" + tag, "screened")]
    if action == "keep":
        groups.append(("original_clean_" + tag, "original"))
    if action == "cut":
        groups.extend([("flagged_original_" + tag, "original"),
                       ("flagged_then_trimmed_" + tag, "screened")])
    return groups


def write_csv(path, rows):
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=path.parent, encoding="utf-8-sig", newline="",
                                     delete=False) as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
        name = f.name
    os.replace(name, path)


def install_report(a, reports):
    old_export = reports.export

    def export(phase, strict=False):
        result = old_export(phase, strict)
        if phase not in ("offline_timed", "fixed_receiver_on"):
            return result
        folder = a.ROOT / "reports" / phase
        source = folder / "items.csv"
        if not source.exists():
            return result
        rows = []
        groups = defaultdict(list)
        with source.open(encoding="utf-8-sig") as f:
            originals = list(csv.DictReader(f))
        pair_csv = (a.N if phase == "offline_timed" else a.Q) / "stages" / phase / "paired-results.csv"
        with pair_csv.open(encoding="utf-8-sig") as handle:
            source_refs = {v["row_digest"]:v["source_ref"] for v in csv.DictReader(handle)}
        for old in originals:
            if old["method"] != "offline":
                continue
            key = (phase, "offline", old["item"], int(old["seed"]), old["provider"], old["receiver"],
                   int(old["level"]), old["arm"], source_refs[old["original_record"]])
            path = a.leaf("offline_intervals", key)
            if not path.exists():
                a.require(not strict, "missing per-boundary measurement or explicit failure")
                continue
            rec = a.past.raw_file(path)
            a.require(rec["key"] == list(key) and rec["original_record"] == old["original_record"],
                      "incorrect measurement attached to handoff")
            for cohort, role in cohorts(rec["action"], rec["review"]):
                m = rec["roles"][role]
                row = {k:old[k] for k in ("dataset", "phase", "provider", "receiver", "arm", "level", "item", "seed")}
                row.update(cohort=cohort, role=role, review=rec["review"], action=rec["action"],
                           clock_state=m["state"], delivered=old["original_delivered" if role=="original" else "cut_delivered"]=="True",
                           original_record=old["original_record"], raw_measurement=m.get("raw"),
                           actual_donor_tokens=m.get("n"), first_pass_donor_us=m.get("first_pass_donor_us"),
                           same_receiver_output=m.get("same_receiver_output"))
                prefix = "original" if role == "original" else "cut"
                for metric in ("correct", "generated", "read", "seconds"):
                    row["first_run_"+metric] = old[prefix+"_"+metric]
                for metric in ("correct", "generated", "input_tokens", "seconds", "donor_generated",
                               "receiver_generated", "donor_seconds", "handoff_seconds", "receiver_seconds"):
                    row["timed_run_"+metric] = m.get(metric)
                for control in ("solo_full", "solo_off"):
                    for metric in ("correct", "generated", "read", "seconds"):
                        row[control+"_"+metric] = old[control+"_"+metric]
                rows.append(row)
                group = tuple(row[k] for k in ("dataset","phase","provider","receiver","arm","level","cohort","review"))
                groups[group].append(row)
        summary = []
        for group, items in sorted(groups.items()):
            delivered = [v for v in items if v["delivered"]]
            measured = sum(v["clock_state"] == "measured" for v in delivered)
            timed = [v for v in delivered if reproduced_clock(v)]
            for label, chosen, run in (("all_delivered", delivered, "first_run_"),
                                       ("paired_continuous_clock", timed, "timed_run_")):
                for condition, p in (("handoff", run), ("receiver_solo_off", "solo_off_"), ("receiver_solo_on", "solo_full_")):
                    r = dict(zip(("dataset","phase","provider","receiver","arm","level","cohort","review"),group))
                    correct = sum(str(v[p+"correct"]).lower()=="true" for v in chosen)
                    stat = lambda k: mean(float(v[k]) for v in chosen) if chosen and all(
                        v[k] is not None and v[k] != "" for v in chosen) else None
                    summary.append(dict(r, population=label, condition=condition,
                                        attempted=len(items), delivered=len(delivered), clock_measured=measured,
                                        clock_output_matched=len(timed),
                                        compared=len(chosen), correct=correct, accuracy=correct/len(chosen) if chosen else None,
                                        mean_generated=stat(p+"generated"), mean_input=stat(p+("input_tokens" if p=="timed_run_" else "read")),
                                        mean_seconds=stat(p+"seconds"),
                                        time_basis="one_clock" if p=="timed_run_" else
                                        "measured_segments" if p=="first_run_" else "original_receiver_control"))
        write_csv(folder/"offline-boundary-items.csv", rows)
        write_csv(folder/"offline-boundary-summary.csv", summary)
        return result
    reports.export = export
