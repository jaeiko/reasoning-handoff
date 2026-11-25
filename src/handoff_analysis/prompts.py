"""Inspect actual saved requests independently of the installed prompt builder."""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from handoff.controlled import Journal, STOP_INSTRUCTION
from handoff.core import digest, read_json


def transition_in_prompt(prompt, prefix):
    """Recognize the instruction only in the Qwen assistant suffix after the transferred text."""
    if not prefix or not isinstance(prompt, str):
        return "unknown"
    opening = "<think>\n" + prefix
    ending = "\n</think>\n\n"
    if prompt.endswith(opening + ending):
        return "instruction_inside_prefix" if prefix.rstrip().endswith(STOP_INSTRUCTION) else "tag_only"
    for separator in ("", "\n", "\n\n"):
        if prompt.endswith(opening + separator + STOP_INSTRUCTION + ending):
            return "stop_instruction"
    return "unrecognized_suffix"


def inspect(directory):
    directory = Path(directory)
    v4 = (directory / "protocol.json").is_file()
    if v4:
        plan = read_json(directory / "protocol.json")
        fingerprint = plan["fingerprint"]
        if digest({k: v for k, v in plan.items() if k != "fingerprint"}) != fingerprint:
            raise ValueError("실행 계획 해시가 다릅니다")
        cases = plan["cases"]
        get = Journal(directory, plan, "transformers").get
    else:
        plan = read_json(directory / "manifest.json")
        fingerprint = plan["fingerprint"]
        planned = read_json(directory / "plan.json")
        if planned["fingerprint"] != fingerprint:
            raise ValueError("실행 계획이 해당 manifest와 다릅니다")
        cases = planned["cases"].values()

        def get(c):
            key = digest(c["key"])
            if key not in planned["cases"]:
                raise ValueError("실행 계획 키 해시가 다릅니다")
            file = directory / "records" / (key + ".json")
            if not file.is_file():
                return None
            row = read_json(file)
            if (row["fingerprint"] != fingerprint or row["key"] != c["key"]
                    or any(row.get(k) != v for k, v in c.items())):
                raise ValueError(f"원기록과 계획이 일치하지 않습니다: {key}")
            return row

    counts, examples = defaultdict(Counter), {}
    synthetic = plan.get("synthetic")
    for c in cases:
        kind = c.get("kind") or c["condition"]
        group = (c["dataset"], kind, c.get("provider"), c["receiver"], c.get("answer_transition"))
        counts[group]["planned"] += 1
        self_half = kind in ("self", "offline_self") and c.get("ratio") == .5
        if self_half:
            counts[group]["self_50_planned"] += 1
        row = get(c)
        if row is None:
            counts[group]["missing_record"] += 1
            continue
        if v4:
            is_mock = row["backend"] == "mock"
            if synthetic is not None and synthetic != is_mock:
                raise ValueError("한 실행에 서로 다른 backend 기록이 있습니다")
            synthetic = is_mock
            stages = {s["name"]: s for s in row["stages"] if s.get("generation")}
            receiver = stages.get("receiver_solve", {}).get("prompt")
            donor = stages.get("donor_thought", {}).get("prompt")
            prefix = row.get("transferred_text")
            thinking = c["receiver_budget"] != 0
        else:
            if row.get("synthetic") != synthetic:
                raise ValueError("원기록과 manifest의 모의 실행 여부가 다릅니다")
            receiver = row.get("prompt") if row.get("generation") else None
            donor = row.get("donor_prompt") if row.get("donor_generation") else None
            prefix = (row.get("prefix") or {}).get("text")
            thinking = row.get("receiver_thinking")
        if not receiver:
            observed = "no_saved_receiver_request"
        elif kind in ("handoff", "self", "online_handoff", "online", "online_self",
                      "offline_trace", "offline_self", "offline_answer", "offline_unrelated"):
            observed = "continuation" if thinking else transition_in_prompt(receiver, prefix)
        else:
            observed = "source_or_solo"
        counts[group][observed] += 1
        if self_half and receiver:
            counts[group]["self_50_with_saved_request"] += 1
        case_file = digest(c if v4 else c["key"])
        donor_file = case_file
        donor_case = c
        if not donor and (*group, observed, "donor") not in examples:
            if v4 and row.get("source_reference"):
                link = row["source_reference"]
                source = get(link["condition"])
                if source is None or source["record_digest"] != link["record_digest"]:
                    raise ValueError("제공 기록 해시가 오프라인 전달 기록과 다릅니다")
                donor_file = digest(link["condition"])
                donor_case = link["condition"]
                donor = next((s["prompt"] for s in source["stages"]
                              if s["name"] == "receiver_solve" and s.get("generation")), None)
            elif not v4 and row.get("source_record_key"):
                donor_file = digest(row["source_record_key"])
                donor_case = planned["cases"][donor_file]
                source = get(donor_case)
                if source is None or digest(source) != row["source_record_digest"]:
                    raise ValueError("제공 기록 해시가 오프라인 전달 기록과 다릅니다")
                donor = source.get("prompt") if source.get("generation") else None
        for role, prompt, file_id in (("receiver", receiver, case_file), ("donor", donor, donor_file)):
            key = (*group, observed, role)
            if prompt and key not in examples:
                request_case = donor_case if role == "donor" else c
                examples[key] = {"dataset": c["dataset"], "kind": kind, "provider": c.get("provider"),
                                 "receiver": c["receiver"], "role": role, "observed": observed,
                                 "item_id": c["item_id"], "seed": c["seed"], "ratio": c.get("ratio"),
                                 "receiver_budget": c.get("receiver_budget"), "prompt": prompt,
                                 "request_item_id": request_case["item_id"], "request_seed": request_case["seed"],
                                 "record_file": "records/" + file_id + ".json",
                                 "case_file": "records/" + case_file + ".json"}
    return {"fingerprint": fingerprint, "code_digest": plan.get("code_digest"),
            "code_revision": plan.get("code_revision"), "synthetic": synthetic,
            "scope": "saved_requests_only", "groups": [
                {"dataset": d, "kind": k, "provider": p, "receiver": r,
                 "planned_transition": t, "counts": dict(count)}
                for (d, k, p, r, t), count in counts.items()], "examples": list(examples.values())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory")
    args = parser.parse_args()
    print(json.dumps(inspect(args.directory), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
