"""Audit actual receiver inputs and report comparisons on the same item and seed."""
from collections import defaultdict
from statistics import mean

from . import controlled as ctl, finishable as policy, verified_handoff as v, visible_finish
from .contracts import answer_domain, constraint_metadata
from .core import MODELS, digest, evaluate_output, parse_trace, question_prompt
from .finishable_study import FREE_GENERATION_KINDS, condition, reuse_measurement, verify
from .runner import case_seed


def summarize(rows):
    n = len(rows)
    return {"n": n, "correct": sum(bool(r["evaluation"]["correct"]) for r in rows),
            "failed": sum(r["status"] != "completed" for r in rows),
            "cost_pairs": sum(r["cost"]["metrics_complete"] for r in rows),
            "delivered": sum(bool(r.get("transferred_text")) for r in rows),
            "no_hint_fallback": sum(bool(r.get("used_no_hint_fallback")) for r in rows),
            "flagged_exposure": sum(bool(r.get("posthoc_exposure")) for r in rows),
            "natural_close": sum(r.get("receiver_thought", {}).get("natural_close", False) for r in rows),
            "context_limit_failures": sum("receiver:context_limit" in r["quality_flags"] for r in rows),
            "context_unavailable": sum("receiver:context_budget_unavailable" in r.get("observations", []) for r in rows),
            "receiver_thought_tokens": (
                round(mean(len(r["receiver_thought"]["ids"]) for r in rows if r.get("receiver_thought")), 2)
                if any(r.get("receiver_thought") for r in rows) else None),
            **{field: round(mean(values), 2) if values else None
               for field in ("input_tokens", "output_tokens", "observed_pipeline_seconds")
               for values in [[r["cost"][field] for r in rows if r["cost"]["metrics_complete"]
                               and r["cost"][field] is not None]]}}


def audit_free_generation(row, item, config, tokenizer):
    """Reconstruct the open thought and grade only newly generated answer tokens."""
    stages, c = row["stages"], row["condition"]
    if not stages and row["status"] in {"unavailable", "interrupted"}:
        return
    if [s["name"] for s in stages] != ["receiver_solve"]:
        raise ctl.IntegrityError("Free generation needs one receiver_solve request")
    stage, = stages
    output, packet = stage["generation"], row.get("transferred_text", "")
    spec = MODELS[c["receiver"]]
    prompt = ctl.think_prompt(tokenizer, spec, question_prompt(item, 3), packet)
    n_input = len(tokenizer.encode(prompt, add_special_tokens=False))
    closing = tokenizer.encode(spec.closing, add_special_tokens=False)
    limit = stage["context_limit"]
    if type(limit) is not int:
        raise ctl.IntegrityError("Free generation has no finite context limit")
    available = limit - n_input - len(closing) - config["answer_tokens"]
    bounded = output.get("bounded_thinking", {})
    if (stage["prompt"] != prompt or stage["prompt_digest"] != digest(prompt)
            or stage["model"] != c["receiver"] or stage["sampling"] != config["sampling"]
            or stage["seed"] != case_seed(c["seed"], item["id"], c["receiver"])
            or stage["input_tokens"] != n_input or output["input_tokens"] != n_input
            or type(limit) is not int or available < 1 or stage["budget"] != limit - n_input
            or stage["thinking_budget"] != available or bounded.get("limit") != available
            or output["output_tokens"] != len(output["ids"]) or len(output["ids"]) > stage["budget"]
            or tokenizer.decode(output["ids"], skip_special_tokens=False) != output["raw_text"]
            or output.get("answer_constraint") != constraint_metadata(answer_domain(item), True)):
        raise ctl.IntegrityError("Free-generation prompt, budget, tokens or answer grammar differs")
    if row["status"] == "interrupted":
        if row["cost"]["metrics_complete"] or row["evaluation"]["correct"]:
            raise ctl.IntegrityError("Interrupted free generation must remain an incomplete failure")
        return
    parsed = parse_trace(output["ids"], tokenizer, spec, spec.opening + "\n", allow_partial=True, allow_empty=True)
    termination = bounded.get("termination")
    natural = termination == "natural"
    trace = {**parsed, "natural_close": natural, "termination": termination,
             "requested_budget": available, "effective_budget": available, "context_limit": limit}
    if (row.get("receiver_thought") != trace or len(parsed["ids"]) > available
            or (parsed["status"] in {"complete", "empty"} and bounded.get("trace_tokens") != len(parsed["ids"]))
            or type(bounded.get("forced_close")) is not bool
            or termination not in {"natural", "budget", "incomplete"}
            or bounded["forced_close"] != (termination == "budget")):
        raise ctl.IntegrityError("Free-generation trace or natural termination differs")
    expected = evaluate_output({**output, "text": parsed.get("answer_text", ""),
                                "answer_raw_text": parsed.get("answer_raw_text", "")}, item, False, True)
    if row.get("answer_evaluation") != expected:
        raise ctl.IntegrityError("Free-generation answer grade differs")
    required_flags = set()
    if parsed["status"] not in {"complete", "empty"}:
        required_flags.add("receiver:invalid_or_unclosed_thought")
    if not parsed["text"].strip() and not packet:
        required_flags.add("source:empty_full_thought")
    if "\ufffd" in parsed["text"]:
        required_flags.add("receiver:invalid_utf8_boundary")
    if not required_flags <= set(row["quality_flags"]):
        raise ctl.IntegrityError("Free generation lost a reasoning quality failure")
    if not natural:
        if "receiver:context_limit" not in row["quality_flags"]:
            raise ctl.IntegrityError("An incomplete free-generation attempt lost its failure flag")
        expected = {**expected, "correct": False, "full_reasoning_incomplete": True}
    if row["quality_flags"]:
        expected = {**expected, "correct": False}
    if (row["evaluation"] != expected or row["status"] != ("quality_failure" if row["quality_flags"] else "completed")):
        raise ctl.IntegrityError("Free-generation failure or final grade differs")


def audit(directory):
    plan, items = verify(directory)
    journal = ctl.Journal(directory, plan, "transformers")
    stored = {p.stem for p in (directory / "records").glob("*.json")}
    rows = {digest(c): journal.get(c) for c in plan["cases"] if digest(c) in stored}
    if set(rows) != stored:
        raise ctl.IntegrityError("Unexpected records")
    records_by_group = defaultdict(list)
    pairs = defaultdict(lambda: defaultdict(list))
    fg_pairs = defaultdict(lambda: defaultdict(list))
    delivered_pairs = defaultdict(lambda: defaultdict(list))
    tokenizers = {}
    samples = []
    for row in rows.values():
        c = row["condition"]
        if row.get("measurement_origin") or digest(c) in plan.get("measurement_reference", {}).get("records", {}):
            reuse_measurement(journal, c, check_only=True)
        item, kind = items[c["item_id"]], c["kind"]
        if row["cost"] != ctl.costs(row):
            raise ctl.IntegrityError("Pipeline token or time accounting differs")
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
            elif kind in ("cross", "cross_assisted", "self_early", *FREE_GENERATION_KINDS):
                packet = source["transferred_text"]
                if kind == "cross_assisted":
                    packet, assist = policy.assisted_packet(public, packet, source["certificate"])
                    if assist != row["arithmetic_assistance"]:
                        raise ctl.IntegrityError("Intermediate calculation provenance differs")
                if packet != row["transferred_text"]:
                    raise ctl.IntegrityError("Packet differs from verified source")
        if kind in FREE_GENERATION_KINDS:
            if row["stages"] or row["status"] in {"completed", "quality_failure"} or "transferred_text" in row:
                expected_source = condition(item, c["seed"], "donor", c["provider"], c["provider"])
                if (row.get("source_reference", {}).get("condition") != expected_source
                        or row.get("used_no_hint_fallback") is not (not bool(row.get("transferred_text")))
                        or row.get("posthoc_exposure") != bool(
                            row.get("transferred_text") and v.unresolved_gold_mention(item, row["transferred_text"]))):
                    raise ctl.IntegrityError("Free generation lost its donor or no-hint fallback identity")
                key = (c["receiver"], row["backend"])
                if key not in tokenizers:
                    if row["backend"] == "mock":
                        from .backend import MockTokenizer
                        tokenizers[key] = MockTokenizer()
                    else:
                        from transformers import AutoTokenizer
                        spec = MODELS[c["receiver"]]
                        tokenizers[key] = AutoTokenizer.from_pretrained(
                            spec.repo, revision=spec.revision, trust_remote_code=False)
                audit_free_generation(row, item, plan["config"], tokenizers[key])
            for ctrl in (("cross", "full", "self_fg") if kind == "cross_fg" else ("self_early", "full")):
                provider = c["receiver"] if ctrl in {"self_early", "self_fg"} else c["provider"] if ctrl == "cross" else None
                peer = rows.get(digest(condition(item, c["seed"], ctrl, c["receiver"], provider)))
                if peer:
                    if ctrl in {"cross", "self_early"} and (
                            row.get("source_reference") != peer.get("source_reference")
                            or row.get("transferred_text") != peer.get("transferred_text")):
                        # A failed donor leaves both arms unavailable without an attached source.
                        raise ctl.IntegrityError("Paired OFF/FG requests did not use the same donor packet")
                    key = (c["dataset"], c["receiver"], kind, ctrl)
                    for arm, record in (("free_generation", row), ("comparison", peer)):
                        fg_pairs[key][arm].append(record)
                        if row.get("transferred_text"):
                            delivered_pairs[key][arm].append(record)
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
    result = {"records": len(rows), "planned": len(plan["cases"]), "samples": samples,
            "all": {"/".join(k): summarize(s) for k, s in records_by_group.items()},
            "matched": {"/".join(k): {arm: summarize(s) for arm, s in arms.items()} for k, arms in pairs.items()}}
    if plan.get("receiver_free_generation"):
        result["free_generation"] = {
            "planned": sum(c["kind"] in FREE_GENERATION_KINDS for c in plan["cases"]),
            "saved": sum(r["condition"]["kind"] in FREE_GENERATION_KINDS for r in rows.values()),
            "matched_all_attempts": {"/".join(k): {arm: summarize(s) for arm, s in arms.items()}
                                     for k, arms in fg_pairs.items()},
            "matched_delivered": {"/".join(k): {arm: summarize(s) for arm, s in arms.items()}
                                  for k, arms in delivered_pairs.items()},
        }
    return result
