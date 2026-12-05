"""Prepare immutable stage-stop cohorts and report paired outcomes."""
import argparse
import csv
import json
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

from . import aime_core_handoff, verified_handoff
from .controlled import (
    CONTEXT_STAGE_PROTOCOLS, IntegrityError, Journal, audit, prepare, sha, stage_protocol, verify,
)
from .core import atomic_json, digest, read_json
from .data import HF_DATA, mmlu_choice
from .stage_stop import donor_prompt
from .transition import add_measurement, metrics


ROOT = Path(__file__).resolve().parents[2]
COHORT = ROOT / "configs/mmlupro_stage_items.tsv"
SOURCE_SHA = {"validation": "139423c23722e480c807ac4a191409a710cfce4eba744c1d641cf88e730e2078",
              "test": "0e24a191921c2f453518a537a8b2117bd137e7714d4ef1565e9ba06c1ecb9ad8"}
SEEDS = {"validation": [17], "test": [17, 29, 43]}


def cohort_items(split, source_file=None):
    """The frozen MMLU-Pro quantitative cohort and its input metadata."""
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    repo, rev, _, _ = HF_DATA["mmlupro"]
    filename = f"data/{split}-00000-of-00001.parquet"
    src = source_file or hf_hub_download(repo, filename, repo_type="dataset", revision=rev)
    if sha(src) != SOURCE_SHA[split]:
        raise IntegrityError("MMLU-Pro source checksum mismatch")
    with COHORT.open(encoding="utf-8") as handle:
        selected = [r for r in csv.DictReader(handle, delimiter="\t") if r["split"] == split]
    ids = [int(r["question_id"]) for r in selected]
    if len(set(ids)) != len(ids) or len(ids) != {"test": 24, "validation": 8}[split]:
        raise IntegrityError("Invalid frozen sample")
    columns = ["question_id", "category", "question", "options", "answer"]
    rows = pq.read_table(src, columns=columns, filters=[("question_id", "in", ids)]).to_pylist()
    source = {r["question_id"]: r for r in rows}
    if len(source) != len(ids) or len(rows) != len(ids):
        raise IntegrityError("Source IDs are missing or duplicated")
    items = []
    for spec in selected:
        row = source[int(spec["question_id"])]
        question, answer = mmlu_choice(row)
        item = {"id": f"mmlupro/{split}/{row['question_id']}", "dataset": "mmlupro", "kind": "choice",
                "question": question, "answer": answer, "category": row["category"], "stage_schema": {
                    "variables": spec["variables"].split(), "hidden_value": spec["hidden_value"]}}
        donor_prompt(item)
        items.append(item)
    meta = {"content_sha256": digest(items),
            "source": {"repo": repo, "revision": rev, "filename": filename, "sha256": sha(src)},
            "selection_sha256": sha(COHORT), "ids": ids, "cohort": split,
            "sampling": "purposive quantitative questions; selected using stems before predictions",
            "option_preprocessing": "remove_na_and_remap_answer_v1"}
    return items, meta


def prepare_cohort(split, output, source_file=None, session=None, single_gpu=False):
    items, meta = cohort_items(split, source_file)
    config = read_json(ROOT / "configs/pilot_mmlupro_evidence.json")
    del config["evidence_pilot"]
    config.update(stage_pilot=True, seeds=SEEDS[split], online_budgets=[256], online_short_source_budget=256)
    if single_gpu:
        config["devices"]["qwen3_8b"] = "cuda:0"
    with tempfile.TemporaryDirectory() as temp:
        path = Path(temp)
        (path / "mmlupro.jsonl").write_text("".join(json.dumps(i, ensure_ascii=False) + "\n" for i in items))
        atomic_json(path / "mmlupro.jsonl.meta.json", meta)
        atomic_json(path / "config.json", config)
        return prepare(path, path / "config.json", output, counts={"mmlupro": len(items)},
                       session=session, purpose="canary" if split == "validation" else "stage_study",
                       datasets=["mmlupro"])


def measure(rows):
    totals = Counter()
    for row in rows:
        add_measurement(totals, row)
    result = metrics(totals, len(rows))
    if not result:
        return None
    times = [r["cost"]["observed_pipeline_seconds"] for r in rows]
    result["mean_wall_seconds"] = mean(times) if all(x is not None for x in times) else None
    result["donor_outcome"] = dict(Counter(r["stage_disposition"] for r in rows if "stage_disposition" in r))
    result["delivered_hints"] = sum(bool(r.get("transferred_text")) for r in rows)
    return result


def received_hint(row):
    prefix = row.get("transferred_text")
    return bool(prefix) and any(
        stage["name"] == "receiver_solve" and "generation" in stage and prefix in stage["prompt"]
        for stage in row["stages"]
    )


def verified_handoff_metrics(rows):
    delivered = []
    missed = Counter()
    for row in rows:
        if received_hint(row):
            delivered.append(row)
        elif row.get("used_no_hint_fallback"):
            missed[row["stage_disposition"]] += 1
        else:
            missed[row["status"]] += 1
    return {
        "attempted": len(rows),
        "delivered": len(delivered),
        "delivery_rate": len(delivered) / len(rows) if rows else None,
        "no_hint_fallbacks": sum(bool(r.get("used_no_hint_fallback")) for r in rows),
        "not_delivered_by_reason": dict(missed),
        "actual_handoffs": measure(delivered),
    }


def stage_method(condition):
    if "stage_cut" in condition:
        if condition["kind"] == "online_self":
            return "self_stop"
        return condition["stage_cut"]
    return "solo_full" if condition["receiver_budget"] == aime_core_handoff.CONTEXT else "solo_capped"


def report(directory, review=None):
    plan, config, items = verify(directory)
    if not config.get("stage_pilot") or not audit(directory)["integrity_ok"]:
        raise IntegrityError("Not a verified stage run")
    journal = Journal(directory, plan, "transformers")
    by_pair = defaultdict(dict)
    review_rows = {}
    for c in plan["cases"]:
        row = journal.get(c)
        if row is None:
            continue
        pair = c["item_id"], c["seed"]
        name = stage_method(c)
        by_pair[pair][name] = row
        if prefix := row.get("transferred_text"):
            key = digest([pair[0], prefix])
            review_rows[key] = {"item_id": pair[0], "text": prefix}
    protocol = stage_protocol(config)
    solo = "solo_full" if protocol in CONTEXT_STAGE_PROTOCOLS else "solo_capped"
    arms = (solo, "no_hint", *sorted(protocol.STOPS))
    self_stop_enabled = config.get("stage_self_stop")
    if self_stop_enabled:
        arms += ("self_stop",)
    complete = {p for p, rows in by_pair.items() if set(rows) == set(arms)}
    index = {i["id"]: i for i in items}
    decisions = {}
    if review:
        raw = read_json(review)
        if raw["protocol"] != plan["fingerprint"] or set(raw["labels"]) != set(review_rows):
            raise IntegrityError("Reviews do not cover exactly this run")
        for k, v in raw["labels"].items():
            if v["decision"] not in ("clean", "exposed", "uncertain") or not v["reason"].strip():
                raise ValueError("Each review requires a decision and reason")
            decisions[k] = v["decision"]
    def matched(pairs):
        result = {}
        for name in arms:
            rows = [by_pair[p][name] for p in sorted(pairs)]
            totals = measure(rows)
            if totals is not None:
                swaps = Counter()
                for p in pairs:
                    single = by_pair[p][solo]["evaluation"].get("correct") is True
                    other = by_pair[p][name]["evaluation"].get("correct") is True
                    swaps["newly_correct"] += other and not single
                    swaps["lost_correct"] += single and not other
                totals.update(swaps)
            result[name] = totals
        return result
    answer = {"protocol": plan["fingerprint"], "planned": len(plan["cases"]),
              "saved": sum(len(k) for k in by_pair.values()), "fully_paired_item_seeds": len(complete),
              "all_fully_paired": matched(complete), "leakage_review": "pending"}
    verified_results = None
    self_results = None
    if protocol is verified_handoff:
        method = verified_handoff.METHOD
        attempts = [rows[method] for rows in by_pair.values() if method in rows]
        delivered_pairs = {pair for pair in complete if received_hint(by_pair[pair][method])}
        verified_results = verified_handoff_metrics(attempts)
        verified_results.update(fully_paired_item_seeds=len(delivered_pairs),
                                fully_paired_actual_handoffs=matched(delivered_pairs))
        answer["verified_handoff"] = verified_results
        if self_stop_enabled:
            self_attempts = [rows["self_stop"] for rows in by_pair.values() if "self_stop" in rows]
            both_delivered = {pair for pair in delivered_pairs
                              if received_hint(by_pair[pair]["self_stop"])}
            self_results = verified_handoff_metrics(self_attempts)
            self_results.update(both_delivered_item_seeds=len(both_delivered),
                                both_delivered=matched(both_delivered))
            answer["self_stop"] = self_results
    if review:
        labels = {p: {decisions[digest([p[0], r["transferred_text"]])] for r in by_pair[p].values()
                      if r.get("transferred_text")} for p in complete}
        clean = {p for p in complete if "exposed" not in labels[p]}
        certain = {p for p in clean if "uncertain" not in labels[p]}
        answer.update(leakage_review="complete", excluded_exposed=sum("exposed" in v for v in labels.values()),
                      exclude_exposed=matched(clean), exclude_exposed_and_uncertain=matched(certain))
        if verified_results is not None:
            verified_results.update(exclude_exposed=matched(delivered_pairs & clean),
                                    exclude_exposed_and_uncertain=matched(delivered_pairs & certain))
        if self_results is not None:
            self_results.update(both_delivered_exclude_exposed=matched(both_delivered & clean),
                                both_delivered_exclude_exposed_and_uncertain=matched(both_delivered & certain))
    template = {"protocol": plan["fingerprint"], "labels": {
        k: {**v, "question": index[v["item_id"]]["question"], "gold": index[v["item_id"]]["answer"],
            "decision": None, "reason": ""} for k, v in review_rows.items()}}
    return answer, template


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sp = p.add_subparsers(dest="cmd", required=True)
    a = sp.add_parser("prepare")
    a.add_argument("split", choices=SEEDS)
    a.add_argument("directory", type=Path)
    a.add_argument("--source-file", type=Path)
    a.add_argument("--session")
    a.add_argument("--single-gpu", action="store_true", help="Place both bf16 models on one sufficiently large GPU")
    a = sp.add_parser("report")
    a.add_argument("directory", type=Path)
    a.add_argument("--review", type=Path)
    a.add_argument("--review-template", type=Path)
    args = p.parse_args()
    if args.cmd == "prepare":
        plan = prepare_cohort(args.split, args.directory, args.source_file, args.session, args.single_gpu)
        print(plan["fingerprint"], len(plan["cases"]))
    else:
        result, template = report(args.directory, args.review)
        if args.review_template:
            with args.review_template.open("x", encoding="utf-8") as handle:
                json.dump(template, handle, indent=2, ensure_ascii=False)
        print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
