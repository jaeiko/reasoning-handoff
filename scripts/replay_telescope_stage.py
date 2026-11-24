"""Answer from four exact positions in the archived validation/10 donor trace."""
import argparse
import hashlib
import time
from pathlib import Path

from transformers import AutoTokenizer

from handoff.backend import create_backend
from handoff.contracts import answer_domain
from handoff.controlled import STOP_INSTRUCTION, baseline, case, now, receiver_prefix
from handoff.core import MODELS, atomic_json, digest, evaluate_output, make_prompt, question_prompt, read_json
from handoff.data import load_items


ARCHIVED_DONOR = "157caf2dbfb4747d8350a03e15a4e9215c61ca03165532e590104a6ca9808c9e"


def archived(root, condition):
    row = read_json(root / "records" / (digest(condition) + ".json"))
    body = {key: val for key, val in row.items() if key != "record_digest"}
    if digest(body) != row["record_digest"] or row["condition"] != condition:
        raise ValueError("Archived record failed validation")
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    root, out = args.reference, args.output
    item, = [r for r in load_items(root / "inputs/mmlupro.jsonl") if r["id"] == "mmlupro/validation/10"]
    small, large = "qwen3_4b", "qwen3_8b"
    source = archived(root, baseline(item, 17, small))
    if source["record_digest"] != ARCHIVED_DONOR:
        raise ValueError("Different source trace")
    donor_spec = MODELS[small]
    tokens = AutoTokenizer.from_pretrained(donor_spec.repo, revision=donor_spec.revision)
    trace = source["receiver_thought"]["ids"]
    conditions = {n: case(item, 17, "offline_trace", large, 0, small, ratio)
                  for n, ratio in [(106, .25), (209, .5), (326, .75)]}
    refs = {n: archived(root, c) for n, c in conditions.items()}
    cfg = read_json(root / "config.json")
    out.mkdir(parents=True, exist_ok=False)
    atomic_json(out / "identity.json", {"script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "source_record": ARCHIVED_DONOR, "donor_revision": donor_spec.revision,
                "receiver_revision": MODELS[large].revision, "source_run": str(root),
                "started": now(), "cost_scope": "receiver replay only"})
    model = create_backend("transformers", MODELS[large], cfg["devices"][large], cfg["dtype"])
    try:
        atomic_json(out / "environment.json", model.metadata)
        for n, ref in refs.items():
            prefix = tokens.decode(trace[:n], skip_special_tokens=False)
            rebuilt = make_prompt(model.tokenizer, model.spec, question_prompt(item, 3), False, prefix)
            if prefix != ref["transferred_text"] or rebuilt != ref["stages"][0]["prompt"]:
                raise ValueError(f"The archived {n}-token input was not reproduced")
        for n in (106, 209, 231, 326):
            prefix = tokens.decode(trace[:n], skip_special_tokens=False)
            reference_stage = refs[209]["stages"][0]
            if n == 231 and ("10,000" in prefix or "10000" in prefix or
                             "(D_telescope / D_eye) squared" not in prefix):
                raise ValueError("Unexpected formula prefix at token 231")
            for mode in ("tag_only", "stop_instruction"):
                c = {**conditions[209], "answer_transition": mode}
                packet = receiver_prefix(c, prefix)
                prompt = make_prompt(model.tokenizer, model.spec, question_prompt(item, 3), False, packet)
                if prompt.count(STOP_INSTRUCTION) != int(mode == "stop_instruction"):
                    raise ValueError("Receiver cue mismatch")
                start = time.perf_counter()
                result = model.generate(prompt, reference_stage["budget"], reference_stage["seed"],
                                        reference_stage["sampling"], answer_domain=answer_domain(item))
                seconds = time.perf_counter() - start
                scored = evaluate_output(result, item, True, True)
                if not scored["output_contract_valid"]:
                    raise ValueError("Receiver generated text outside the direct answer")
                atomic_json(out / f"{n}-{mode}.json", {"mode": mode, "prefix_tokens": n, "prefix": prefix,
                            "prefix_ids": trace[:n], "prompt": prompt, "prompt_digest": digest(prompt),
                            "seed": reference_stage["seed"], "sampling": reference_stage["sampling"],
                            "generation": result, "receiver_seconds": seconds, "evaluation": scored})
                print(n, mode, scored["answer"], scored["correct"], flush=True)
        atomic_json(out / "complete.json", {"completed": now(), "answers": 8})
    finally:
        model.close()


if __name__ == "__main__":
    main()
