"""Audit actual receiver inputs and report comparisons on the same item and seed."""
from collections import defaultdict
from statistics import mean

from . import controlled as ctl, finishable as policy, verified_handoff as v, visible_finish
from .core import digest
from .finishable_study import condition, reuse_measurement, verify


def summarize(rows):
    n = len(rows)
    return {"n": n, "correct": sum(bool(r["evaluation"]["correct"]) for r in rows),
            "failed": sum(r["status"] != "completed" for r in rows),
            "cost_pairs": sum(r["cost"]["metrics_complete"] for r in rows),
            **{field: round(mean(values), 2) if values else None
               for field in ("input_tokens", "output_tokens", "observed_pipeline_seconds")
               for values in [[r["cost"][field] for r in rows if r["cost"]["metrics_complete"]
                               and r["cost"][field] is not None]]}}


def audit(directory):
    plan, items = verify(directory)
    journal = ctl.Journal(directory, plan, "transformers")
    stored = {p.stem for p in (directory / "records").glob("*.json")}
    rows = {digest(c): journal.get(c) for c in plan["cases"] if digest(c) in stored}
    if set(rows) != stored:
        raise ctl.IntegrityError("Unexpected records")
    records_by_group = defaultdict(list)
    pairs = defaultdict(lambda: defaultdict(list))
    samples = []
    for row in rows.values():
        c = row["condition"]
        if row.get("measurement_origin") or digest(c) in plan.get("measurement_reference", {}).get("records", {}):
            reuse_measurement(journal, c, check_only=True)
        item, kind = items[c["item_id"]], c["kind"]
        public = policy.public_item(item)
        if row["status"] == "completed" and kind == "donor":
            raw, selected = row["donor_thought"]["text"], row["selected_prefix"]
            proof = policy.certificate(public, selected) if selected else None
            if selected and (not raw.lstrip().startswith(selected) or policy.reject_candidate(public, selected, proof)):
                raise ctl.IntegrityError("Invalid source boundary or explicit domain")
            actual = policy.packet(public, selected, raw, row["handoff_verification"]["reason"], proof)
            if proof != row["certificate"] or actual != (row["transferred_text"], row["stage_disposition"]):
                raise ctl.IntegrityError("Archived source cannot reproduce the handoff")
        if kind == "donor":
            continue
        records_by_group[(c["dataset"], c["receiver"], kind)].append(row)
        if row.get("source_reference"):
            ref = row["source_reference"]
            source = rows[digest(ref["condition"])]
            if source["record_digest"] != ref["record_digest"] or source["cost"] != row["source_cost"]:
                raise ctl.IntegrityError("Incorrect source cost or identity")
            if "identical_pipeline_reference" in row:
                if (row["evaluation"] != source["evaluation"] or row["transferred_text"] != source["transferred_text"]
                        or row["identical_pipeline_reference"] != source["record_digest"]):
                    raise ctl.IntegrityError("Mismatched repeated-condition reference")
            elif kind in ("cross", "cross_assisted", "self_early"):
                packet = source["transferred_text"]
                if kind == "cross_assisted":
                    packet, assist = policy.assisted_packet(public, packet, source["certificate"])
                    if assist != row["arithmetic_assistance"]:
                        raise ctl.IntegrityError("Intermediate calculation provenance differs")
                if packet != row["transferred_text"]:
                    raise ctl.IntegrityError("Packet differs from verified source")
        if row.get("stages") and row["stages"][-1]["name"] == "receiver_visible":
            stage = row["stages"][-1]
            prompt, packet = stage["prompt"], row.get("transferred_text", "")
            if (stage["prompt_digest"] != digest(prompt) or not prompt.endswith("Calculation: ")
                    or visible_finish.INSTRUCTION not in prompt or ctl.STOP_INSTRUCTION not in prompt
                    or "</think>" not in prompt or (packet and packet + "\n\n" + ctl.STOP_INSTRUCTION not in prompt)):
                raise ctl.IntegrityError("Actual receiver prompt differs from frozen intervention")
            if v.answer_cue(public, packet):
                raise ctl.IntegrityError("Explicit final answer cue in transmitted packet")
        if kind != "cross":
            continue
        source = rows.get(digest(condition(item, c["seed"], "donor", c["provider"], c["provider"])), {})
        certificate = source.get("certificate") or {}
        samples.append({"item": item["id"], "seed": c["seed"], "receiver": c["receiver"],
                        "previously_observed": item["id"] in plan["previously_observed_in_source_run_or_replay"],
                        "disposition": row.get("stage_disposition"), "packet": bool(row.get("transferred_text")),
                        "flagged_exposure": row.get("posthoc_exposure"), "certificate_type": certificate.get("kind"),
                        "formula": policy.bound_expression(certificate) if certificate else None,
                        "formula_predicts_key": str(certificate["derived"]) == str(item["answer"]) if certificate else None,
                        "answer": row["evaluation"].get("answer"), "gold": item["answer"],
                        "correct": row["evaluation"]["correct"]})
        for ctrl in ("direct", "line_no_hint", "self_early", "full", "cross_assisted"):
            provider = c["receiver"] if ctrl == "self_early" else c["provider"] if ctrl == "cross_assisted" else None
            peer = rows.get(digest(condition(item, c["seed"], ctrl, c["receiver"], provider)))
            if peer:
                key = (c["dataset"], c["receiver"], ctrl)
                pairs[key]["cross"].append(row)
                pairs[key]["comparison"].append(peer)
    return {"records": len(rows), "planned": len(plan["cases"]), "samples": samples,
            "all": {"/".join(k): summarize(s) for k, s in records_by_group.items()},
            "matched": {"/".join(k): {arm: summarize(s) for arm, s in arms.items()} for k, arms in pairs.items()}}
