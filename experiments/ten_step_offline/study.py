"""Offline ten-step handoff for LogiQA and ZebraLogic.

The donor (solo_steps) thinks with the school GPU's ten-step instruction; its saved
thinking is cut after each completed '[END STEP N]' and the cut goes to the other
model (handoff) or back to itself (self), either with thinking closed and an
immediate answer (force) or inside an open thinking block that the receiver
continues (free generation, *_fg). Plain solo ON/OFF baselines run with the same
question prompt. src/handoff is used as a library and is never modified, so the
main LogiQA pipeline's fingerprint is unaffected.

Usage (from the repository root, with src on PYTHONPATH):
  python experiments/ten_step_offline/study.py run --config CONFIG --data DATA --output DIR
      [--stage all|solo|receive|receive_fg] [--model KEY] [--backend transformers|mock]
  python experiments/ten_step_offline/study.py audit DIR
  python experiments/ten_step_offline/study.py summarize DIR
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from handoff import runner  # noqa: E402
from handoff.backend import ContextBudgetError  # noqa: E402
from handoff.contracts import answer_domain  # noqa: E402
from handoff.core import (  # noqa: E402
    MODELS, atomic_json, digest, make_free_generation_prompt, make_prompt,
    parse_continuation, parse_trace, read_json, validate_text,
)
from handoff.data import load_items  # noqa: E402
from handoff.exposure import DETECTOR_VERSION, exposure_audit  # noqa: E402
from handoff.plan import FG_ANSWER_TOKENS  # noqa: E402

from steps import STEP_REQUEST, STEPS, ends_at_step, missing_reason, step_cuts  # noqa: E402

EXPERIMENT = "ten_step_offline_v1"
SOLO_CONDITIONS = ("solo_steps", "solo_on", "solo_off")
FORCE = ("handoff", "self")
FREE = ("handoff_fg", "self_fg")
STAGES = ("all", "solo", "receive", "receive_fg")
DATASETS = ("logiqa", "zebralogic")
FILES = ("steps.py", "study.py")
REQUIRED = {
    "models", "seeds", "steps", "self_steps", "solo_conditions", "provider_max_new_tokens",
    "receiver_max_new_tokens", "dtype", "sampling", "devices", "prompt_version",
    "answer_policy", "receiver_free_generation",
}

# Tests replace this to load a scripted model.
initialize_model = runner.initialize_model


def experiment_digest():
    return {name: hashlib.sha256((HERE / name).read_bytes()).hexdigest() for name in FILES}


def validate_config(config):
    missing, extra = REQUIRED - set(config), set(config) - REQUIRED - {"experiment"}
    if missing or extra:
        raise ValueError(f"10단계 설정 키가 다릅니다: 누락 {sorted(missing)}, 추가 {sorted(extra)}")
    models = config["models"]
    if len(models) != 2 or len(set(models)) != 2 or any(m not in MODELS for m in models):
        raise ValueError("서로 다른 등록 모델 두 개가 필요합니다")
    if any(MODELS[m].family != "qwen3" for m in models):
        raise ValueError("10단계 실험은 Qwen3 thinking 템플릿에서만 검증했습니다")
    if config["answer_policy"] != "finite" or config["prompt_version"] not in (2, 3):
        raise ValueError("finite 답변 정책과 prompt_version 2 또는 3이 필요합니다")
    for key in ("steps", "self_steps"):
        values = config[key]
        if not values or values != sorted(set(values)) or any(s not in STEPS for s in values):
            raise ValueError(f"{key}는 1~10 사이의 오름차순 단계 목록이어야 합니다")
    conditions = config["solo_conditions"]
    if "solo_steps" not in conditions or any(c not in SOLO_CONDITIONS for c in conditions):
        raise ValueError(f"solo_conditions는 solo_steps를 포함한 {SOLO_CONDITIONS}의 부분집합")
    if type(config["receiver_free_generation"]) is not bool:
        raise ValueError("receiver_free_generation은 true/false")
    if not config["seeds"] or any(type(s) is not int for s in config["seeds"]):
        raise ValueError("seed는 정수 목록")
    return config


def open_store(config, data_path, output, backend):
    items = load_items(data_path)
    datasets = {i["dataset"] for i in items}
    if backend == "mock":
        if datasets != {"synthetic"}:
            raise ValueError("모의 실행에는 합성 fixture만 사용합니다")
    elif not datasets <= set(DATASETS) or len(datasets) != 1:
        raise ValueError(f"자료는 {DATASETS} 중 한 데이터셋이어야 합니다: {sorted(datasets)}")
    for item in items:
        answer_domain(item)  # finite answers: validate before loading weights
    meta_path = Path(str(data_path) + ".meta.json")
    metadata = read_json(meta_path) if meta_path.exists() else {"source": "local_file_without_manifest"}
    if metadata.get("content_sha256") and metadata["content_sha256"] != digest(items):
        raise ValueError("자료 파일과 자료 manifest의 해시가 다릅니다")
    pinned = {**config, "experiment": {
        "name": EXPERIMENT, "files": experiment_digest(), "step_request": STEP_REQUEST,
        "detector_version": DETECTOR_VERSION,
    }}
    return runner.Store(output, pinned, items, backend, metadata)


def question(store, item, steps=False):
    return store.question(item) + (STEP_REQUEST if steps else "")


def solo_key(condition, item, key, seed):
    return [condition, item["id"], key, seed]


def record_solo(store, model, key, item, seed, condition):
    identity = solo_key(condition, item, key, seed)
    if store.get(identity):
        return
    thinking = condition != "solo_off"
    prompt = make_prompt(model.tokenizer, MODELS[key], question(store, item, condition == "solo_steps"),
                         thinking)
    store.event("request_started", key=identity, prompt_digest=digest(prompt))
    started = time.perf_counter()
    output = model.generate(
        prompt,
        store.config["provider_max_new_tokens"] if thinking else store.config["receiver_max_new_tokens"],
        runner.case_seed(seed, item["id"], key),
        store.config["sampling"]["on" if thinking else "off"],
        **store.answer_kwargs(item, thinking),
    )
    seconds = time.perf_counter() - started
    trace, scored, extra = None, dict(output), {}
    if thinking:
        # A cap-ended (partial) trace keeps the steps it completed, as in the live run.
        trace = parse_trace(output["ids"], model.tokenizer, MODELS[key], prompt,
                            allow_partial=True, allow_empty=True)
        scored["text"] = trace["answer_text"]
        scored["answer_raw_text"] = trace.get("answer_raw_text", "")
    if condition == "solo_steps":
        found, errors = ({}, [])
        if trace["status"] in ("complete", "partial"):
            found, errors = step_cuts(trace["ids"], model.tokenizer)
        reason = missing_reason(trace["status"], errors)
        cuts = {}
        for step in STEPS:
            cut = found.get(step)
            if cut is None:
                cuts[str(step)] = {"error": reason}
                continue
            try:
                validate_text(cut["text"])
            except ValueError as error:
                cuts[str(step)] = {"error": "invalid_control_marker: " + str(error)}
                continue
            cuts[str(step)] = {
                "text": cut["text"], "token_count": cut["token_count"],
                "exposure": exposure_audit(cut["text"], item["answer"], item["kind"]),
            }
        extra = {"cuts": cuts, "steps_completed": len(found), "step_format_errors": errors,
                 "missing_step_reason": None if len(found) == len(STEPS) else reason}
    evaluation = runner.evaluation(scored, item, not thinking, store.strict)
    if thinking and trace["status"] != "complete":
        evaluation = {**evaluation, "correct": False, "answer_evaluation": evaluation}
    store.save(identity, {
        "status": "completed", "condition": condition, "item_id": item["id"],
        "dataset": item["dataset"], "provider": None, "receiver": key, "seed": seed,
        **runner.judgment_fields(item, None, key), "receiver_thinking": thinking,
        "prompt": prompt, "generation": output, "trace": trace, **extra,
        "solo_request_seconds": seconds if store.backend != "mock" else None,
        "evaluation": evaluation,
    })


def run_solos(store, selected=None):
    for key in selected or store.config["models"]:
        wanted = [(c, item, seed) for item in store.items for seed in store.config["seeds"]
                  for c in store.config["solo_conditions"]]
        if all(store.get(solo_key(c, item, key, seed)) for c, item, seed in wanted):
            continue
        model = initialize_model(store, key)
        try:
            for condition, item, seed in wanted:
                record_solo(store, model, key, item, seed, condition)
        finally:
            model.close()


def receiver_cases(config, items, receiver, free_generation):
    kinds = FREE if free_generation else FORCE
    for provider in config["models"]:
        own = provider == receiver
        for item in items:
            for seed in config["seeds"]:
                for step in config["self_steps"] if own else config["steps"]:
                    yield kinds[1] if own else kinds[0], item, provider, seed, step


def receiver_key(condition, item, provider, receiver, seed, step):
    return [condition, item["id"], provider, receiver, seed, step]


def run_receivers(store, selected=None, *, free_generation=False):
    if free_generation and not store.config["receiver_free_generation"]:
        raise ValueError("receiver_free_generation: true 설정에서만 receive_fg를 실행합니다")
    for provider in store.config["models"]:
        for item in store.items:
            for seed in store.config["seeds"]:
                if store.get(solo_key("solo_steps", item, provider, seed)) is None:
                    raise ValueError(f"solo_steps 누락: {provider} {item['id']} seed {seed}. solo를 먼저 끝내세요")
    for receiver in selected or store.config["models"]:
        cases = list(receiver_cases(store.config, store.items, receiver, free_generation))
        if all(store.get(receiver_key(c, i, p, receiver, s, n)) for c, i, p, s, n in cases):
            continue
        model = initialize_model(store, receiver)
        try:
            for condition, item, provider, seed, step in cases:
                receive(store, model, condition, item, provider, receiver, seed, step,
                        free_generation)
        finally:
            model.close()


def receive(store, model, condition, item, provider, receiver, seed, step, free_generation):
    identity = receiver_key(condition, item, provider, receiver, seed, step)
    if store.get(identity):
        return
    source = store.get(solo_key("solo_steps", item, provider, seed))
    common = {
        "condition": condition, "item_id": item["id"], "dataset": item["dataset"],
        "provider": provider, "receiver": receiver, "seed": seed, "step": step,
        **runner.judgment_fields(item, provider, receiver), "receiver_thinking": free_generation,
        "timing_regime": "offline_cached_prefix", "source_record_key": source["key"],
        "source_record_digest": digest(source),
    }
    cut = source["cuts"][str(step)]
    if "error" in cut:
        store.save(identity, {**common, "status": "step_unavailable", "reason": cut["error"],
                              "evaluation": {"correct": False}})
        return
    prefix, spec = cut["text"], MODELS[receiver]
    options = store.answer_kwargs(item, free_generation)
    max_new_tokens, budget = store.config["receiver_max_new_tokens"], None
    if free_generation:
        prompt = make_free_generation_prompt(model.tokenizer, spec, question(store, item), prefix)
        budget = runner.free_generation_budget(model, spec, prompt,
                                               store.config["provider_max_new_tokens"])
        options.pop("fit_context", None)
        options["thinking_budget"] = budget["effective_thought_tokens"]
        max_new_tokens = (budget["effective_thought_tokens"] + budget["closing_tokens"]
                          + FG_ANSWER_TOKENS)
    else:
        prompt = make_prompt(model.tokenizer, spec, question(store, item), False, prefix)
    store.event("request_started", key=identity)
    started = time.perf_counter()
    try:
        if budget and budget["effective_thought_tokens"] < 1:
            raise ContextBudgetError("추가 풀이와 최종 답변 예약 공간을 함께 확보할 수 없습니다")
        output = model.generate(
            prompt, max_new_tokens, runner.case_seed(seed, item["id"], receiver),
            store.config["sampling"]["on" if free_generation else "off"], **options,
        )
    except ContextBudgetError as error:
        store.save(identity, {**common, "status": "invalid_source",
                              "reason": "receiver_context_limit", "detail": str(error),
                              "free_generation_budget": budget, "evaluation": {"correct": False}})
        return
    seconds = time.perf_counter() - started
    scored, extra = output, {}
    if free_generation:
        continuation = parse_continuation(output["ids"], model.tokenizer, spec)
        scored = {**output, "text": continuation["answer_text"],
                  "answer_raw_text": continuation.get("answer_raw_text", "")}
        bounded = output.get("bounded_thinking") or {}
        extra = {"free_generation_budget": budget, "continuation": {
            "status": continuation["status"], "tokens": len(continuation["ids"]),
            "text": continuation["text"], "termination": bounded.get("termination"),
            "natural_close": bounded.get("termination") == "natural",
            "zero_additional_thought": not continuation["text"].strip(),
        }}
    store.save(identity, {
        **common, **extra, "status": "completed", "prompt": prompt,
        "prefix": {"text": prefix, "token_count": cut["token_count"]},
        "receiver_prefix_tokens": len(model.tokenizer.encode(prefix, add_special_tokens=False)),
        "generation": output,
        "receiver_request_seconds": seconds if store.backend != "mock" else None,
        "evaluation": runner.fg_evaluation(scored, item, extra, store.strict) if free_generation
        else runner.evaluation(scored, item, strict=store.strict),
        "exposure": exposure_audit(prefix, item["answer"], item["kind"]),
    })


def planned_keys(config, items):
    keys = [solo_key(c, item, m, s) for m in config["models"] for item in items
            for s in config["seeds"] for c in config["solo_conditions"]]
    for free in (False, True) if config["receiver_free_generation"] else (False,):
        for receiver in config["models"]:
            keys += [receiver_key(c, i, p, receiver, s, n)
                     for c, i, p, s, n in receiver_cases(config, items, receiver, free)]
    return keys


def load_rows(directory):
    rows = {}
    for path in (Path(directory) / "records").glob("*.json"):
        row = read_json(path)
        rows[digest(row["key"])] = row
    return rows


def audit(directory):
    """Recheck every saved record against its source; write audit.json."""
    directory = Path(directory)
    manifest = read_json(directory / "manifest.json")
    config, items = manifest["config"], read_json(directory / "data_snapshot.json")["items"]
    rows = load_rows(directory)
    errors = []

    def fail(key, issue, detail=""):
        errors.append({"key": key, "issue": issue, "detail": detail})

    tokenizers = {}

    def tokenizer(key):
        if key not in tokenizers:
            if manifest["backend"] == "mock":
                from handoff.backend import MockTokenizer
                tokenizers[key] = MockTokenizer()
            else:
                from transformers import AutoTokenizer
                spec = MODELS[key]
                tokenizers[key] = AutoTokenizer.from_pretrained(
                    spec.repo, revision=spec.revision, trust_remote_code=False)
        return tokenizers[key]

    planned = planned_keys(config, items)
    missing = [k for k in planned if digest(k) not in rows]
    for name, row in rows.items():
        key = row["key"]
        if row.get("fingerprint") != manifest["fingerprint"]:
            fail(key, "fingerprint")
            continue
        if row["condition"] == "solo_steps":
            if STEP_REQUEST not in row["prompt"]:
                fail(key, "step_prompt")
            trace = row["trace"]
            found, step_errors = ({}, [])
            if trace["status"] in ("complete", "partial"):
                found, step_errors = step_cuts(trace["ids"], tokenizer(row["receiver"]))
            for step in STEPS:
                saved = row["cuts"][str(step)]
                if step in found:
                    if saved.get("text") != found[step]["text"] or \
                            saved.get("token_count") != found[step]["token_count"]:
                        fail(key, "step_cut", step)
                    elif not ends_at_step(saved["text"], step):
                        fail(key, "step_end_marker", step)
                elif "error" not in saved:
                    fail(key, "step_cut_without_marker", step)
            if row["steps_completed"] != len(found):
                fail(key, "steps_completed")
        elif row["condition"] in ("solo_on", "solo_off"):
            if STEP_REQUEST in row["prompt"]:
                fail(key, "baseline_has_step_prompt")
        else:
            source = rows.get(digest(row["source_record_key"]))
            if source is None or digest(source) != row["source_record_digest"]:
                fail(key, "source_link")
                continue
            cut = source["cuts"][str(row["step"])]
            if row["status"] == "step_unavailable":
                if "error" not in cut or row["reason"] != cut["error"]:
                    fail(key, "unavailable_reason")
                if row["evaluation"]["correct"] is not False:
                    fail(key, "unavailable_scored")
                continue
            if row["status"] != "completed":
                continue
            if row["prefix"]["text"] != cut.get("text"):
                fail(key, "prefix")
                continue
            prompt, prefix = row["prompt"], row["prefix"]["text"]
            if STEP_REQUEST in prompt:
                fail(key, "receiver_has_step_prompt")
            if row["condition"] in FREE:
                if not prompt.endswith("<think>\n" + prefix):
                    fail(key, "fg_prompt")
                spec = MODELS[row["receiver"]]
                again = parse_continuation(row["generation"]["ids"], tokenizer(row["receiver"]), spec)
                if again["status"] != row["continuation"]["status"] or \
                        again["text"] != row["continuation"]["text"]:
                    fail(key, "continuation")
                if not row["continuation"]["natural_close"] and row["evaluation"]["correct"] is not False:
                    fail(key, "capped_fg_scored")
            elif not prompt.endswith("<think>\n" + prefix + "\n</think>\n\n"):
                fail(key, "force_prompt")
    report = {
        "experiment": EXPERIMENT, "fingerprint": manifest["fingerprint"],
        "planned": len(planned), "saved": len(rows), "missing": len(missing),
        "complete": not missing, "integrity_ok": not errors, "errors": errors,
    }
    atomic_json(directory / "audit.json", report)
    return report


def _rate(values):
    values = [v for v in values if v is not None]
    return {"n": len(values), "correct": sum(values),
            "accuracy": round(sum(values) / len(values), 4) if values else None}


def summarize(directory):
    """Accuracy by condition, direction and step; donor step completion; FG vs force."""
    directory = Path(directory)
    rows = list(load_rows(directory).values())
    solo = defaultdict(list)
    steps_hist, reasons = defaultdict(Counter), defaultdict(Counter)
    for row in rows:
        if row["condition"] in SOLO_CONDITIONS:
            solo[(row["condition"], row["receiver"])].append(row["evaluation"]["correct"])
        if row["condition"] == "solo_steps":
            steps_hist[row["receiver"]][row["steps_completed"]] += 1
            if row["missing_step_reason"]:
                reasons[row["receiver"]][row["missing_step_reason"]] += 1
    groups = defaultdict(lambda: {"all": [], "delivered": [], "exposed": 0, "unavailable": Counter()})
    by_key = {}
    for row in rows:
        if row["condition"] not in FORCE + FREE:
            continue
        group = groups[(row["condition"], f"{row['provider']}->{row['receiver']}", row["step"])]
        correct = row["evaluation"]["correct"]
        group["all"].append(correct)
        if row["status"] == "completed":
            group["delivered"].append(correct)
            group["exposed"] += bool(row["exposure"]["gold_surface_match"])
        else:
            group["unavailable"][row.get("reason")] += 1
        by_key[tuple(row["key"])] = row
    table = []
    for (condition, direction, step), g in sorted(groups.items()):
        table.append({
            "condition": condition, "direction": direction, "step": step,
            "all_attempts": _rate(g["all"]), "delivered_only": _rate(g["delivered"]),
            "gold_surface_in_prefix": g["exposed"], "unavailable": dict(g["unavailable"]),
        })
    # Same item, cut and direction: free generation vs force answer.
    pairs = defaultdict(lambda: Counter())
    for key, row in by_key.items():
        if row["condition"] not in FREE or row["status"] != "completed":
            continue
        partner = by_key.get((row["condition"][:-3],) + key[1:])
        if not partner or partner["status"] != "completed":
            continue
        fg, force = row["evaluation"]["correct"], partner["evaluation"]["correct"]
        pairs[(row["condition"], row["step"])][f"fg_{int(bool(fg))}_force_{int(bool(force))}"] += 1
    fg_rows = [r for r in rows if r["condition"] in FREE and r["status"] == "completed"]
    report = {
        "experiment": EXPERIMENT,
        "solo": {f"{c}/{m}": _rate(v) for (c, m), v in sorted(solo.items())},
        "donor_steps_completed": {m: dict(sorted(h.items())) for m, h in steps_hist.items()},
        "donor_missing_step_reasons": {m: dict(r) for m, r in reasons.items()},
        "receivers": table,
        "fg_vs_force_paired": {f"{c}/step{s}": dict(v) for (c, s), v in sorted(pairs.items())},
        "fg_natural_close": sum(r["continuation"]["natural_close"] for r in fg_rows),
        "fg_thought_cap_reached": sum(not r["continuation"]["natural_close"] for r in fg_rows),
        "fg_zero_additional_thought": sum(r["continuation"]["zero_additional_thought"] for r in fg_rows),
    }
    atomic_json(directory / "summary.json", report)
    return report


def run(config_path, data_path, output, backend="transformers", stage="all", model=None):
    config = validate_config(read_json(config_path))
    if stage not in STAGES or backend not in ("transformers", "mock"):
        raise ValueError("지원하지 않는 stage 또는 backend")
    if model and model not in config["models"]:
        raise ValueError(f"설정에 없는 모델: {model}")
    selected = [model] if model else None
    with runner.locked(output):
        store = open_store(config, data_path, output, backend)
        store.event("stage_started", stage=stage, experiment=EXPERIMENT)
        try:
            if stage in ("all", "solo"):
                run_solos(store, selected)
            if stage in ("all", "receive"):
                run_receivers(store, selected)
            if stage == "receive_fg" or (stage == "all" and config["receiver_free_generation"]):
                run_receivers(store, selected, free_generation=True)
            report = audit(output)
            if not report["integrity_ok"]:
                raise ValueError("10단계 기록 검수 실패. audit.json의 errors를 확인하세요")
        except BaseException as error:
            store.event("stage_failed", stage=stage, error_type=type(error).__name__,
                        message=str(error))
            raise
        store.event("stage_completed", stage=stage)
    return {"output": str(output), "fingerprint": store.fingerprint, "stage": stage}


def main(argv=None):
    parser = argparse.ArgumentParser(description="오프라인 10단계 풀이 전달 실험")
    sub = parser.add_subparsers(dest="command", required=True)
    execution = sub.add_parser("run")
    execution.add_argument("--config", required=True)
    execution.add_argument("--data", required=True)
    execution.add_argument("--output", required=True)
    execution.add_argument("--stage", choices=STAGES, default="all")
    execution.add_argument("--model")
    execution.add_argument("--backend", choices=["transformers", "mock"], default="transformers")
    for name in ("audit", "summarize"):
        sub.add_parser(name).add_argument("directory")
    args = parser.parse_args(argv)
    if args.command == "run":
        result = run(args.config, args.data, args.output, args.backend, args.stage, args.model)
    elif args.command == "audit":
        result = audit(args.directory)
    else:
        result = summarize(args.directory)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if args.command == "audit" and not result["integrity_ok"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
