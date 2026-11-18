"""Isolated, short-prefix diagnosis; never changes benchmark prompts or results."""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from collections import Counter
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

from .contracts import FiniteAnswerGrammar, answer_domain
from .core import MODELS, atomic_json, digest, make_prompt, parse_trace, question_prompt
from .runner import case_seed, code_hash, locked, runtime_info

VARIANTS = ("legacy_v2", "remove_reasoning_ban", "explicit_think")
BAN = ("Do not output explanations, reasoning steps, Markdown, or any other text "
       "outside this final answer.")


def now():
    return datetime.now(timezone.utc).isoformat()


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def variant_question(item, variant):
    if variant not in VARIANTS:
        raise ValueError("알 수 없는 지시문 조건")
    original = question_prompt(item, 2)
    if variant == "legacy_v2":
        return original
    # Edit only our suffix; never replace matching text inside the actual question.
    suffix = original[len(item["question"]):]
    if suffix.count(BAN) != 1:
        raise ValueError("기존 지시문이 검토한 버전과 다릅니다")
    suffix = suffix.replace(BAN, "Do not output Markdown or any other text outside the final answer.")
    suffix = suffix.replace("Do not include units or a derivation.", "Do not include units.")
    revised = item["question"] + suffix
    return revised + ("\n/think" if variant == "explicit_think" else "")


def classify(ids, tokenizer, spec, prompt):
    trace = parse_trace(ids, tokenizer, spec, prompt, allow_partial=True, allow_empty=True)
    status = trace["status"]
    if status == "empty":
        return "empty_closed"
    if status == "complete":
        return "nonempty_closed"
    if status == "partial" and trace["text"].strip():
        return "nonempty_started"
    if status == "partial" or (status == "partial_invalid" and not trace["text"].strip()):
        return "undecided_whitespace"
    return "structural_" + status


def inspect_case(case, tokenizer):
    import torch

    row, item = case["record"], case["item"]
    spec = MODELS[row["receiver"]]
    manifest = case["source_manifest"]
    if (row["condition"] != "solo_on" or row["receiver"] != "qwen3_8b"
            or manifest.get("synthetic") is not False
            or manifest["models"][spec.key] != asdict(spec)
            or row["fingerprint"] != manifest["fingerprint"]
            or row["item_id"] != item["id"]):
        raise ValueError("원본의 모델·문항·실제 단독 ON 조건이 맞지 않습니다")
    raw = json.dumps(row, ensure_ascii=False, indent=2).encode() + b"\n"
    if hashlib.sha256(raw).hexdigest() != case["source_sha256"]:
        raise ValueError("원본 JSON의 보존 해시가 맞지 않습니다")
    gen = row["generation"]
    prompt = make_prompt(tokenizer, spec, variant_question(item, "legacy_v2"), True)
    if prompt != row["prompt"]:
        raise ValueError("지시문 원본을 정확히 재구성하지 못했습니다")
    if tokenizer.decode(gen["ids"], skip_special_tokens=False) != gen["raw_text"]:
        raise ValueError("원래 토큰을 해독한 내용과 생성 원문이 다릅니다")
    prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)
    if len(prompt_ids) != gen["input_tokens"] or len(gen["ids"]) != gen["output_tokens"]:
        raise ValueError("토큰 수가 원본과 다릅니다")
    closing = tokenizer.encode(spec.closing, add_special_tokens=False)
    grammar = FiniteAnswerGrammar(tokenizer, answer_domain(item), len(prompt_ids), closing, True)
    # Replaying real tokens tests the intervention point without loading weights.
    scores = torch.zeros((1, len(tokenizer)))
    free_steps = 0
    for count in range(min(len(gen["ids"]), 64) + 1):
        prefix = torch.tensor([prompt_ids + gen["ids"][:count]])
        if grammar.node(prefix) is not None:
            break
        if grammar(prefix, scores) is not scores:
            raise ValueError("사고 종료 전 답변 제약이 점수를 변경했습니다")
        free_steps += 1
    observed = classify(gen["ids"], tokenizer, spec, prompt)
    expected = {"empty": "empty_closed", "complete": "nonempty_closed"}
    if expected.get(row["trace"]["status"]) != observed or case["cohort"] != (
            "observed_empty" if observed == "empty_closed" else "nonempty_control"):
        raise ValueError("원래 풀이 상태·진단 대조군과 원문이 다릅니다")
    return {"item_id": item["id"], "cohort": case["cohort"],
            "original_status": row["trace"]["status"],
            "observed": observed,
            "raw_decode_matches": True, "legacy_prompt_matches": True,
            "preclose_scores_unchanged_steps": free_steps,
            "source_sha256": case["source_sha256"]}


def prepare(cases_path, protection_path, output, seeds, max_new_tokens=64, tokenizer=None):
    cases = json.loads(Path(cases_path).read_text())
    protection = json.loads(Path(protection_path).read_text())
    output = Path(output).resolve()
    if output.is_relative_to(Path(protection["protected_suite"]).resolve()):
        raise ValueError("기존 실험 폴더 안에는 진단 결과를 쓸 수 없습니다")
    if not seeds or len(seeds) != len(set(seeds)) or any(type(s) is not int for s in seeds):
        raise ValueError("seed는 중복 없는 정수 목록이어야 합니다")
    if type(max_new_tokens) is not int or not 32 <= max_new_tokens <= 256:
        raise ValueError("이 진단은 32~256 새 토큰의 초기 풀이 검사만 지원합니다")
    if not protection.get("protected_gpu_uuids") or not cases:
        raise ValueError("보호할 GPU와 원본 문항 증거가 필요합니다")
    if tokenizer is None:
        from transformers import AutoTokenizer

        spec = MODELS["qwen3_8b"]
        tokenizer = AutoTokenizer.from_pretrained(spec.repo, revision=spec.revision,
                                                trust_remote_code=False)
    inspected = [inspect_case(case, tokenizer) for case in cases]
    if len({tuple(c["record"]["key"]) for c in cases}) != len(cases):
        raise ValueError("원본 문항이 중복됐습니다")
    configs = [c["source_manifest"]["config"] for c in cases]
    if any(c != configs[0] for c in configs):
        raise ValueError("원본 생성 설정이 서로 다릅니다")
    prompts = [{variant: make_prompt(tokenizer, MODELS["qwen3_8b"],
                                    variant_question(c["item"], variant), True)
                for variant in VARIANTS} for c in cases]
    schedule = [[i, seed, variant] for i in range(len(cases))
                for seed in seeds for variant in VARIANTS]
    # Reproduction probes precede the randomized, predeclared comparison order.
    schedule.sort(key=lambda k: (0 if k[1] == cases[k[0]]["record"]["seed"]
                                and k[2] == "legacy_v2" else 1, digest(k)))
    plan = {"schema_version": 1, "diagnostic_only": True, "created_at_utc": now(),
            "scope": "early_empty_trace_not_answer_accuracy_or_full_trace_completion",
            "code_digest": code_hash(), "cases": cases, "protection": protection,
            "inspection": inspected, "prompts": prompts, "variants": list(VARIANTS),
            "seeds": seeds, "max_new_tokens": max_new_tokens, "schedule": schedule,
            "sampling": configs[0]["sampling"]["on"], "dtype": configs[0]["dtype"],
            "prefill_chunk_size": configs[0].get("prefill_chunk_size"),
            "runtime_source_packages": cases[0]["source_manifest"]["runtime"]["packages"],
            "no_replacement_of_original_results": True}
    plan["fingerprint"] = digest(plan)
    output.mkdir(parents=True, exist_ok=False)
    atomic_json(output / "plan.json", plan)
    atomic_json(output / "inspection.json", inspected)
    return {"output": str(output), "cases": len(cases), "planned_probes": len(schedule),
            "fingerprint": plan["fingerprint"]}


def gpu_guard(protected_uuids):
    inventory = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=uuid,name", "--format=csv,noheader"], text=True,
        timeout=15).strip().splitlines()
    if len(inventory) != 1:
        raise ValueError("한 대의 GPU만 보이는 별도 세션에서 실행해야 합니다")
    uuid, name = [v.strip() for v in inventory[0].split(",", 1)]
    if not uuid.startswith("GPU-") or uuid in protected_uuids:
        raise ValueError("ZebraLogic이 사용하는 GPU에는 모델을 올릴 수 없습니다")
    apps = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader"],
        text=True, timeout=15).strip()
    if any(line.split(",", 1)[0].strip() == uuid for line in apps.splitlines()):
        raise ValueError("별도 GPU에 이미 다른 계산 작업이 있습니다")
    return {"uuid": uuid, "name": name, "protected_gpu_is_different": True}


def verify_sources(plan):
    missing = []
    for name, expected in plan["protection"]["source_files_sha256"].items():
        path = Path(name)
        if not path.is_file():
            missing.append(name)
        elif sha256(path) != expected:
            raise ValueError("원본 보존 해시가 변경되었습니다: " + name)
    if missing:
        raise ValueError("원본 보존 확인에 필요한 공유 폴더가 없습니다")


def summarize_probe(directory):
    directory = Path(directory)
    plan = json.loads((directory / "plan.json").read_text())
    rows = [json.loads(p.read_text()) for p in (directory / "records").glob("*.json")]
    expected = {tuple(k) for k in plan["schedule"]}
    seen = set()
    for row in rows:
        key = (row["case_index"], row["seed"], row["variant"])
        if (key not in expected or key in seen
                or row["fingerprint"] != plan["fingerprint"]
                or row["item_id"] != plan["cases"][key[0]]["item"]["id"]):
            raise ValueError("진단 결과가 사전 계획과 다르거나 중복됐습니다")
        seen.add(key)
    groups = []
    for i, case in enumerate(plan["cases"]):
        for variant in VARIANTS:
            selected = [r for r in rows if r["case_index"] == i and r["variant"] == variant]
            groups.append({"item_id": case["item"]["id"], "cohort": case["cohort"],
                           "variant": variant, "saved": len(selected),
                           "expected": len(plan["seeds"]),
                           "outcomes": dict(Counter(r["observed"] for r in selected))})
    result = {"diagnostic_only": True, "saved": len(rows),
              "expected": len(expected), "complete": seen == expected,
              "groups": groups, "reproduction": [
                  {"item_id": r["item_id"], "matches_original_token_prefix": r["reproduced"]}
                  for r in rows if r["reproduced"] is not None],
              "causal_scope": "selected_cases_and_seeds_only_not_dataset_failure_rate"}
    atomic_json(directory / "summary.json", result)
    return result


def run_probe(directory):
    from .backend import TransformersBackend

    directory = Path(directory)
    plan = json.loads((directory / "plan.json").read_text())
    fingerprint = plan.pop("fingerprint")
    if fingerprint != digest(plan) or plan["code_digest"] != code_hash():
        raise ValueError("사전에 고정한 계획 또는 실행 코드가 변경됐습니다")
    plan["fingerprint"] = fingerprint
    verify_sources(plan)
    hardware = gpu_guard(plan["protection"]["protected_gpu_uuids"])
    runtime = runtime_info()
    for package in ("torch", "transformers"):
        if runtime["packages"][package] != plan["runtime_source_packages"][package]:
            raise ValueError("원본과 다른 핵심 라이브러리입니다: " + package)
    with locked(directory):
        if (directory / "execution.json").exists():
            raise ValueError("진단 실행을 덮어쓰지 않습니다. 별도 출력에서 새 계획을 만드세요")
        atomic_json(directory / "execution.json", {"started_at_utc": now(),
                    "gpu": hardware, "runtime": runtime, "code_digest": code_hash()})
        records = directory / "records"
        records.mkdir(exist_ok=False)
        model = None
        try:
            model = TransformersBackend(MODELS["qwen3_8b"], "cuda:0", plan["dtype"])
            for i, seed, variant in plan["schedule"]:
                case = plan["cases"][i]
                prompt = plan["prompts"][i][variant]
                item = case["item"]
                actual_seed = case_seed(seed, item["id"], "qwen3_8b")
                gen = model.generate(prompt, plan["max_new_tokens"], actual_seed,
                                     plan["sampling"], answer_domain=answer_domain(item),
                                     thinking=True, fit_context=True,
                                     prefill_chunk_size=plan["prefill_chunk_size"])
                original = case["record"]["generation"]["ids"]
                reproduced = None
                if variant == "legacy_v2" and seed == case["record"]["seed"]:
                    reproduced = gen["ids"] == original[:plan["max_new_tokens"]]
                row = {"fingerprint": fingerprint, "case_index": i, "item_id": item["id"],
                       "variant": variant, "seed": seed, "actual_seed": actual_seed,
                       "prompt": prompt, "prompt_digest": digest(prompt), "generation": gen,
                       "observed": classify(gen["ids"], model.tokenizer, model.spec, prompt),
                       "reproduced": reproduced, "diagnostic_only": True}
                atomic_json(records / (digest([i, seed, variant]) + ".json"), row)
                print(json.dumps({"item": item["id"], "variant": variant,
                                  "seed": seed, "observed": row["observed"]}), flush=True)
            verify_sources(plan)
            atomic_json(directory / "run_status.json", {"finished_at_utc": now(),
                        "status": "complete", "original_sources_unchanged": True})
        except BaseException as error:
            atomic_json(directory / "run_status.json", {"finished_at_utc": now(),
                        "status": "failed", "error_type": type(error).__name__,
                        "error": str(error), "partial_records_preserved": True})
            raise
        finally:
            if model is not None:
                model.close()
            summarize_probe(directory)
    return summarize_probe(directory)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prep = commands.add_parser("prepare")
    prep.add_argument("--cases", required=True)
    prep.add_argument("--protection", required=True)
    prep.add_argument("--output", required=True)
    prep.add_argument("--seeds", nargs="+", type=int, default=list(range(17, 49)))
    prep.add_argument("--max-new-tokens", type=int, default=64)
    for name in ("run", "summarize"):
        sub = commands.add_parser(name)
        sub.add_argument("directory")
    args = parser.parse_args()
    if args.command == "prepare":
        result = prepare(args.cases, args.protection, args.output, args.seeds, args.max_new_tokens)
    elif args.command == "run":
        result = run_probe(args.directory)
    else:
        result = summarize_probe(args.directory)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
