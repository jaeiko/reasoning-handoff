"""Fresh, interleaved bidirectional study on the previously frozen calculation inputs."""
import argparse
import contextlib
import csv
import dataclasses
from .locks import flock
import json
import shutil
import time
from collections import Counter
from pathlib import Path

from . import controlled as ctl, finishable as policy, verified_handoff as v, visible_finish
from .backend import ContextBudgetError, create_backend
from .core import MODELS, atomic_json, digest, make_prompt, read_json
from .data import HF_DATA, load_items
from .runner import case_seed, code_hash, locked, runtime_info
from .stage_domains import verify_input
from .stage_study import COHORT, SOURCE_SHA

MODELS_USED = ("qwen3_4b", "qwen3_8b")
SETTINGS = ("models", "devices", "dtype", "seeds", "sampling", "answer_tokens", "prefill_chunk_size")
REFERENCE_RELEASE = ("a0c16ca57089b1da85a7a498a7cce35f485a4ea3",
                     "79106dc103fb27047f40d53ee55eb0db234a82d07f847ad0d16afd5c97d3079d")
FREE_GENERATION_REFERENCE_RELEASE = (
    "e6bf3f1121443fb7b99a85f54379352f8d51f665",
    "b63e22c653dcfc0d57c08b15a81c193192d43869f99a5940f978128dde69e2e5",
)
FREE_GENERATION_KINDS = frozenset({"cross_fg", "self_fg"})


def condition(item, seed, kind, receiver, provider=None):
    return {"item_id": item["id"], "dataset": item["dataset"], "seed": seed, "kind": kind,
            "receiver": receiver, "provider": provider}


def schedule(groups, seeds, *, receiver_free_generation=False, models_used=MODELS_USED):
    # Preserve the former prospective study's numeric AIME order, independent of the JSONL export order.
    groups = dict(groups)
    if "aime2025" in groups:
        groups["aime2025"] = sorted(groups["aime2025"], key=lambda row: int(row["id"].rsplit("/", 1)[-1]))
    cases = []
    for seed in seeds:
        for start in range(0, max(map(len, groups.values())), 2):
            full = []
            for i in (start, start + 1):
                for name, items in groups.items():
                    if i >= len(items):
                        continue
                    item = items[i]
                    models = models_used if i % 2 == 0 else models_used[::-1]
                    for provider, receiver in (models, models[::-1]):
                        for kind, target in (("donor", provider), ("cross", receiver),
                                             ("cross_assisted", receiver), ("self_early", provider)):
                            cases.append(condition(item, seed, kind, target, provider))
                            if receiver_free_generation and kind in {"cross", "self_early"}:
                                fg_kind = "cross_fg" if kind == "cross" else "self_fg"
                                cases.append(condition(item, seed, fg_kind, target, provider))
                        for kind in ("direct", "line_no_hint"):
                            cases.append(condition(item, seed, kind, receiver))
                        full.append(condition(item, seed, "full", receiver))
            cases.extend(full)
    return cases


def verify_cohort(name, items, meta):
    if meta.get("content_sha256") != digest(items) or any(i["dataset"] != name for i in items):
        raise ctl.IntegrityError("Input content differs from metadata")
    if name != "mmlupro":
        verify_input(name, items, meta)
        return
    with COHORT.open(encoding="utf-8") as file:
        ids = [int(row["question_id"]) for row in csv.DictReader(file, delimiter="\t") if row["split"] == "test"]
    repo, revision, _, _ = HF_DATA[name]
    source = meta["source"]
    if (meta["cohort"] != "test" or meta["selection_sha256"] != ctl.sha(COHORT) or meta["ids"] != ids
            or [i["id"] for i in items] != [f"mmlupro/test/{n}" for n in ids]
            or (source["repo"], source["revision"], source["sha256"]) != (repo, revision, SOURCE_SHA["test"])):
        raise ctl.IntegrityError("MMLU-Pro quantitative cohort differs from frozen selection")


def source_matches_policy(public, row):
    raw, selected = row["donor_thought"]["text"], row["selected_prefix"]
    proof = policy.certificate(public, selected) if selected else None
    if selected and (not proof or not raw.lstrip().startswith(selected) or policy.reject_candidate(public, selected, proof)):
        return False
    packet = policy.packet(public, selected, raw, row["handoff_verification"]["reason"], proof)
    return proof == row["certificate"] and packet == (row["transferred_text"], row["stage_disposition"])


def reusable_packet(journal, selected, item, case, row):
    """Reuse an old request only when today's policy would send the same text."""
    kind = case["kind"]
    if kind in ("full", "direct", "line_no_hint"):
        return True
    public = policy.public_item(item)
    text = row.get("transferred_text", "")
    if row.get("posthoc_exposure") != bool(text and v.unresolved_gold_mention(item, text)):
        return False
    if kind == "donor":
        return row["status"] == "completed" and source_matches_policy(public, row)
    link = row.get("source_reference")
    if not link or selected.get(digest(link["condition"])) != link["record_digest"]:
        return False
    if kind == "cross_assisted":
        provider = case["provider"]
        donor = journal.get(condition(item, case["seed"], "donor", provider, provider))
        if donor is None or selected.get(digest(donor["condition"])) != donor["record_digest"]:
            return False
        return policy.assisted_packet(public, donor["transferred_text"], donor["certificate"]) == (
            text, row.get("arithmetic_assistance"))
    return True


def freeze_reference(parent, directory, plan, items):
    if parent.parent != directory.parent or parent == directory:
        raise ctl.IntegrityError("A reference run must be a sibling of the new run")
    old = read_json(parent / "protocol.json")
    free_generation = plan.get("receiver_free_generation", False)
    release = FREE_GENERATION_REFERENCE_RELEASE if free_generation else REFERENCE_RELEASE
    policy_version = policy.VERSION if free_generation else "finishable_pre_answer_v4"
    original_cases = [c for c in plan["cases"] if c["kind"] not in FREE_GENERATION_KINDS]
    if ((old["commit"], old["code_digest"]) != release or old["policy"] != policy_version
            or old["fingerprint"] != digest({k: v for k, v in old.items() if k != "fingerprint"})
            or any(old[key] != plan[key] for key in ("config", "files", "counts", "source_protocols"))
            or old["cases"] != original_cases
            or any(ctl.sha(parent / n) != h for n, h in plan["files"].items())):
        raise ctl.IntegrityError("Reference code, cases, model settings or inputs differ")
    journal = ctl.Journal(parent, old, "transformers")
    selected, observed = {}, set(plan["previously_observed_in_source_run_or_replay"])
    for case in plan["cases"]:
        if (row := journal.get(case)) is None:
            continue
        if case["kind"] == "cross":
            observed.add(case["item_id"])
        item = items[case["item_id"]]
        if (free_generation or case["kind"] in ("full", "direct", "line_no_hint")
                or not (policy.named_area_target(item) or policy.threshold_target(item))):
            if reusable_packet(journal, selected, item, case, row):
                selected[digest(case)] = row["record_digest"]
    plan["previously_observed_in_source_run_or_replay"] = sorted(observed)
    plan["measurement_reference"] = {"run": parent.name, "protocol": old["fingerprint"], "records": selected}
    for name in ("environment.json", *("environment/" + k + ".json" for k in MODELS_USED)):
        write_or_match(directory / name, read_json(parent / name))


def reuse_measurement(journal, case, *, check_only=False):
    reference = journal.plan.get("measurement_reference", {})
    key = digest(case)
    parent_hash = reference.get("records", {}).get(key)
    if parent_hash is None:
        return
    parent = journal.path.parent / reference["run"]
    old = read_json(parent / "records" / (key + ".json"))
    stored_hash = old.pop("record_digest")
    if (old["condition"] != case or old["protocol"] != reference["protocol"]
            or stored_hash != parent_hash or digest(old) != parent_hash):
        raise ctl.IntegrityError("Referenced raw measurement changed")
    old["protocol"] = journal.plan["fingerprint"]
    old["measurement_origin"] = {"run": parent.name, "protocol": reference["protocol"], "record_digest": parent_hash}
    if link := old.get("source_reference"):
        source = journal.get(link["condition"])
        if source is None or source.get("measurement_origin", {}).get("record_digest") != link["record_digest"]:
            raise ctl.IntegrityError("Referenced source or receiver no longer matches")
        if "identical_pipeline_reference" in old:
            if old["identical_pipeline_reference"] != link["record_digest"]:
                raise ctl.IntegrityError("Referenced identical request differs")
            old["identical_pipeline_reference"] = source["record_digest"]
        old["source_reference"] = {**link, "record_digest": source["record_digest"]}
    old["record_digest"] = digest(old)
    saved = journal.get(case)
    if saved is None and not check_only:
        atomic_json(journal.path / "records" / (key + ".json"), old)
    elif saved != old:
        raise ctl.IntegrityError("Imported measurement differs from its original")


def prepare(previous, directory, reuse=None, *, receiver_free_generation=False):
    if type(receiver_free_generation) is not bool:
        raise ValueError("receiver_free_generation must be a boolean")
    directory.mkdir(parents=True, exist_ok=True)
    with locked(directory):
        if (directory / "protocol.json").exists():
            raise FileExistsError("Use run to resume an existing frozen protocol")
        inputs = directory / "inputs"
        inputs.mkdir(exist_ok=True)
        common, files, groups, ancestors = None, {}, {}, {}
        previously_measured = set()
        for replay in (previous / "diagnostics").glob("*/plan.json"):
            cases = read_json(replay).get("cases", [])
            previously_measured.update(c["item"] for c in cases if isinstance(c, dict) and isinstance(c.get("item"), str))
        for name, count in v.DATASETS.items():
            for model in MODELS_USED:
                origin = previous / model / (name + "-context")
                old = read_json(origin / "protocol.json")
                config = read_json(origin / "config.json")
                if (old["fingerprint"] != digest({k: x for k, x in old.items() if k != "fingerprint"})
                        or old["config_digest"] != digest(config)):
                    raise ctl.IntegrityError("Unverified parent manifest or configuration")
                previously_measured.update(c["item_id"] for c in old["cases"] if c["kind"] == "online"
                                           and (origin / "records" / (digest(c) + ".json")).is_file())
                settings = {k: config[k] for k in SETTINGS}
                if common is None:
                    common = settings
                if (settings != common or config["stage_provider"] != model
                        or settings["seeds"] != [17, 29, 43] or set(settings["models"]) != set(MODELS_USED)
                        or config["online_datasets"] != [name] or config["stage_protocol"] != v.PROTOCOL):
                    raise ctl.IntegrityError("Source direction, cohort, seeds or inference settings mismatch")
                ancestors[f"{name}/{model}"] = old["fingerprint"]
                for suffix in (".jsonl", ".jsonl.meta.json"):
                    rel = "inputs/" + name + suffix
                    actual = ctl.sha(origin / rel)
                    if actual != old["files"][rel] or actual != files.get(rel, actual):
                        raise ctl.IntegrityError("Source input hash differs: " + rel)
                    if rel not in files:
                        shutil.copyfile(origin / rel, directory / rel)
                    files[rel] = actual
            groups[name] = load_items(inputs / (name + ".jsonl"))
            if len(groups[name]) != count:
                raise ctl.IntegrityError("Incomplete cohort: " + name)
            verify_cohort(name, groups[name], read_json(inputs / (name + ".jsonl.meta.json")))
        plan = {"policy": policy.VERSION, "code_digest": code_hash(), "commit": ctl.revision(),
                "config": common, "files": files, "source_protocols": ancestors, "counts": v.DATASETS,
                "previously_observed_in_source_run_or_replay": sorted(previously_measured),
                "cases": schedule(groups, common["seeds"], receiver_free_generation=receiver_free_generation)}
        if receiver_free_generation:
            plan["receiver_free_generation"] = True
        if reuse is not None:
            freeze_reference(reuse, directory, plan, {i["id"]: i for group in groups.values() for i in group})
        plan["fingerprint"] = digest(plan)
        atomic_json(directory / "protocol.json", plan)
        return plan


LOCAL_PAIRS = (("qwen3_1_7b", "qwen3_4b"), MODELS_USED)
LOCAL_KEYS = ("boundary", "execution", "weight_quantization", "kv_cache_gpu_token_limit", "preliminary_label")
# One value for both models, so the pair can never differ in precision.
WEIGHT_QUANTIZATION = (None, "int8_weight_only")


def models_of(plan):
    """Server plans use the fixed 4B/8B pair; a local plan freezes its own pair."""
    return tuple(plan["config"]["models"]) if plan.get("local_variant") else MODELS_USED


def download_inputs(output, datasets):
    """Rebuild the frozen cohort from the pinned public sources; every file is checksum-verified."""
    from huggingface_hub import HfApi, hf_hub_download

    from . import stage_domains, stage_queue
    from .stage_study import cohort_items

    if not datasets or set(datasets) - set(v.DATASETS):
        raise ValueError("Unknown dataset")
    output.mkdir(parents=True, exist_ok=False)
    for name in datasets:
        if name == "mmlupro":
            items, meta = cohort_items("test")
            verify_cohort(name, items, meta)
            (output / "mmlupro.jsonl").write_text(
                "".join(json.dumps(i, ensure_ascii=False) + "\n" for i in items), encoding="utf-8")
            atomic_json(output / "mmlupro.jsonl.meta.json", meta)
            continue
        repo, rev, _, checksum = stage_domains.SOURCES[name]
        files = sorted(f for f in HfApi().list_repo_files(repo, repo_type="dataset", revision=rev)
                       if f.endswith(".jsonl"))
        for filename in files:
            path = Path(hf_hub_download(repo, filename, repo_type="dataset", revision=rev))
            if ctl.sha(path) == checksum:
                stage_queue.export(name, path, output)
                break
        else:
            raise ctl.IntegrityError("No source file matches the pinned checksum: " + name)


def validate_local(config):
    """Single-GPU preliminary variant: one resident model; BF16 compute and BF16 KV values.
    Weights may be stored INT8 (weight-only), identically for both models; the KV cache is never quantized."""
    if set(config) != set(SETTINGS) | set(LOCAL_KEYS):
        raise ValueError("Local configuration keys differ")
    models = tuple(config["models"])
    if models not in LOCAL_PAIRS or config["devices"] != dict.fromkeys(models, "cuda:0"):
        raise ValueError("Local runs use a same-release Qwen3 pair on cuda:0")
    if (config["dtype"] != "bfloat16" or config["execution"] != "sequential_single_gpu"
            or config["boundary"] != "sentence_budget"):
        raise ValueError("Local runs keep BF16 compute and load one model at a time")
    if config["weight_quantization"] not in WEIGHT_QUANTIZATION:
        raise ValueError("Unsupported weight storage (KV cache quantization is not allowed)")
    limits = config["kv_cache_gpu_token_limit"]
    if (not isinstance(limits, dict) or set(limits) != set(models)
            or any(x is not None and (type(x) is not int or x < 1) for x in limits.values())):
        raise ValueError("Per-model GPU KV token limits must be positive integers or null")
    if not isinstance(config["preliminary_label"], str) or not config["preliminary_label"].strip():
        raise ValueError("A preliminary label is required")
    seeds = config["seeds"]
    if not isinstance(seeds, list) or not seeds or len(set(seeds)) != len(seeds) or any(
            type(x) is not int or x < 0 for x in seeds):
        raise ValueError("Seeds must be distinct non-negative integers")


def prepare_local(inputs, config_path, directory, *, receiver_free_generation=False):
    """Prepare without the server's source runs: same frozen items and policy, a local model pair."""
    config = read_json(config_path)
    validate_local(config)
    names = [n for n in v.DATASETS if (inputs / (n + ".jsonl")).exists()]
    if not names:
        raise ValueError("No frozen inputs found")
    directory.mkdir(parents=True, exist_ok=False)
    with locked(directory):
        (directory / "inputs").mkdir()
        files, groups = {}, {}
        for name in names:
            for suffix in (".jsonl", ".jsonl.meta.json"):
                rel = "inputs/" + name + suffix
                shutil.copyfile(inputs / (name + suffix), directory / rel)
                files[rel] = ctl.sha(directory / rel)
            groups[name] = load_items(directory / "inputs" / (name + ".jsonl"))
            if len(groups[name]) != v.DATASETS[name]:
                raise ctl.IntegrityError("Incomplete cohort: " + name)
            verify_cohort(name, groups[name], read_json(directory / "inputs" / (name + ".jsonl.meta.json")))
        plan = {"policy": policy.VERSION, "code_digest": code_hash(), "commit": ctl.revision(),
                "config": config, "files": files, "source_protocols": {},
                "counts": {n: v.DATASETS[n] for n in names},
                "previously_observed_in_source_run_or_replay": [],
                "local_variant": {"label": config["preliminary_label"],
                                  "execution": "sequential_single_gpu_one_resident_model",
                                  "weights": config["weight_quantization"] or "bfloat16",
                                  "compute": "bfloat16",
                                  "kv_cache_values": "bfloat16_unquantized",
                                  "kv_cache_cpu_offload_above_tokens": config["kv_cache_gpu_token_limit"],
                                  "not_comparable_to": "server_4b_8b_dual_gpu_finishable_runs"},
                "cases": schedule(groups, config["seeds"], receiver_free_generation=receiver_free_generation,
                                  models_used=tuple(config["models"]))}
        if receiver_free_generation:
            plan["receiver_free_generation"] = True
        plan["fingerprint"] = digest(plan)
        atomic_json(directory / "protocol.json", plan)
        return plan


def verify(directory):
    p = read_json(directory / "protocol.json")
    if (p["code_digest"] != code_hash() or p["commit"] != ctl.revision() or p["policy"] != policy.VERSION
            or p["fingerprint"] != digest({k: a for k, a in p.items() if k != "fingerprint"})
            or any(ctl.sha(directory / name) != sha for name, sha in p["files"].items())):
        raise ctl.IntegrityError("Code, manifest or frozen inputs changed")
    groups = {name: load_items(directory / "inputs" / (name + ".jsonl")) for name in p["counts"]}
    free_generation = p.get("receiver_free_generation", False)
    if (type(free_generation) is not bool
            or p["cases"] != schedule(groups, p["config"]["seeds"], receiver_free_generation=free_generation,
                                      models_used=models_of(p))):
        raise ctl.IntegrityError("Case schedule differs")
    return p, {item["id"]: item for rows in groups.values() for item in rows}


def source_trial(journal, model, item, seed, config):
    public = policy.public_item(item)

    def record(verifier):
        journal.active["handoff_verification"] = {
            "reason": verifier.reason, "checks": verifier.checks, "wall_seconds": verifier.seconds,
            "certificates": verifier.events, "rejections": verifier.rejections,
        }
        journal.checkpoint()

    verifier = v.LiveVerifier(model.tokenizer, model.spec, public, record, reject_candidate=policy.reject_candidate,
                              find_candidate=policy.certificate)
    record(verifier)
    source = ctl.thought(journal, model, public, seed, config, "context", "", "donor_thought",
                         question=policy.donor_question(public), watch_thought=verifier)
    record(verifier)
    # A natural close without usable reasoning is a held attempt. Preserve it and measure the actual fallback.
    if not source["text"].strip():
        journal.active["observations"].append("held_empty_source")
        journal.active["quality_flags"] = [flag for flag in journal.active["quality_flags"]
                                          if flag != "donor_thought:empty_thought"]
    proof = verifier.events[-1]["proof"] if verifier.events else None
    text, disposition = policy.packet(public, verifier.selected, source["text"], verifier.reason, proof)
    journal.active.update(transferred_text=text, stage_disposition=disposition, selected_prefix=verifier.selected,
                          certificate=proof, posthoc_exposure=bool(text and v.unresolved_gold_mention(item, text)))
    return {"correct": None, "output_contract_valid": True}


def visible_trial(journal, condition_info, model, item, config, packet):
    prefix = ctl.receiver_prefix({"stage_cut": "finishable", "receiver_budget": 0,
                                  "answer_transition": "stop_instruction"}, packet)
    prompt = make_prompt(model.tokenizer, model.spec, item["question"] + "\n\n" + visible_finish.INSTRUCTION,
                         False, prefix) + "Calculation: "
    seed = case_seed(condition_info["seed"], item["id"], model.spec.key)
    stage = {"name": "receiver_visible", "prompt": prompt, "prompt_digest": digest(prompt), "seed": seed,
             "model": model.spec.key, "sampling": config["sampling"], "visible_lines": 1, "work_limit": 96}
    journal.active["pending_stage"] = stage
    journal.checkpoint()
    output, score, elapsed = visible_finish.generate(model, prompt, item, seed, config, lines=1, work_limit=96)
    if (len(model.tokenizer.encode(prompt, add_special_tokens=False)) != output["input_tokens"]
            or len(output["ids"]) != output["output_tokens"]
            or model.tokenizer.decode(output["ids"], skip_special_tokens=False) != output["raw_text"]):
        raise ctl.IntegrityError("Receiver token accounting mismatch")
    journal.active["stages"].append({**stage, "generation": output, "request_seconds": elapsed})
    journal.active["pending_stage"] = None
    return score


def attach_source(journal, row):
    journal.active.update(source_reference={"condition": row["condition"], "record_digest": row["record_digest"]},
                          source_cost=row["cost"])


def one(journal, c, item, models, config):
    kind, seed = c["kind"], c["seed"]
    model = models[c["receiver"]]
    journal.start(c)
    start = time.perf_counter()
    try:
        if kind == "donor":
            score = source_trial(journal, model, item, seed, config)
        elif kind in {"direct", "full"}:
            score = ctl.solve(journal, model, item, seed, config, "context" if kind == "full" else 0,
                              "" if kind == "full" else ctl.STOP_INSTRUCTION)
        else:
            packet = ""
            if c["provider"]:
                provider = c["provider"]
                source = journal.get(condition(item, seed, "donor", provider, provider))
                if source is None or source["status"] != "completed":
                    raise ctl.Unavailable("No completed donor record")
                attach_source(journal, source)
                packet = source["transferred_text"]
                journal.active.update(stage_disposition=source["stage_disposition"], transferred_text=packet,
                                      used_no_hint_fallback=not bool(packet), packet_origin="donor_and_question")
                if kind == "cross_assisted":
                    packet, assist = policy.assisted_packet(policy.public_item(item), packet, source["certificate"])
                    journal.active.update(transferred_text=packet, arithmetic_assistance=assist,
                                          packet_origin="external_arithmetic" if assist else "donor_and_question")
                    if not assist:
                        same = journal.get(condition(item, seed, "cross", c["receiver"], provider))
                        if not same or not same["cost"]["metrics_complete"] or same["transferred_text"] != packet:
                            raise ctl.Unavailable("Missing identical receiver request")
                        journal.active["identical_pipeline_reference"] = same["record_digest"]
                        journal.active["posthoc_exposure"] = same["posthoc_exposure"]
                        attach_source(journal, same)
                        journal.active["observed_wall_seconds"] = 0.0
                        return journal.finish(same["status"], evaluation=same["evaluation"])
            journal.active["posthoc_exposure"] = bool(packet and v.unresolved_gold_mention(item, packet))
            if kind in FREE_GENERATION_KINDS:
                # The same verified packet remains in an OPEN thought. Use the same
                # remaining-context policy as the solo full control, reserving its answer.
                score = ctl.solve(journal, model, item, seed, config, "context", packet)
            else:
                score = visible_trial(journal, c, model, item, config, packet)
        journal.active["observed_wall_seconds"] = time.perf_counter() - start
        if not score["output_contract_valid"]:
            journal.active["quality_flags"].append("invalid_output_contract")
        if journal.active["quality_flags"]:
            score = {**score, "correct": False}
        return journal.finish("quality_failure" if journal.active["quality_flags"] else "completed", evaluation=score)
    except (ctl.Unavailable, ContextBudgetError) as error:
        if kind in FREE_GENERATION_KINDS and isinstance(error, ContextBudgetError):
            journal.active["observations"].append("receiver:context_budget_unavailable")
        journal.active["observed_wall_seconds"] = time.perf_counter() - start
        return journal.finish("unavailable", error=str(error), metrics_complete=journal.active["pending_stage"] is None)


def stop_file(directory):
    """Beside the run folder, like the progress sidecars, so it never touches the frozen record set."""
    return directory.with_name(directory.name + ".stop")


def request_stop(directory):
    """Save point: the running process finishes and saves its current condition, then exits."""
    atomic_json(stop_file(directory), {"requested_at": ctl.now()})


def stop_requested(directory):
    return stop_file(directory).exists()


def run(directory, *, limit=None):
    if limit is not None and (type(limit) is not int or limit < 1):
        raise ValueError("limit must be a positive number of new conditions")
    plan, items = verify(directory)
    config = plan["config"]
    journal = ctl.Journal(directory, plan, "transformers")
    with locked(directory), contextlib.ExitStack() as stack:
        shared = stack.enter_context((directory.parent / ".controlled-pilot.lock").open("a"))
        flock(shared, blocking=False)
        if plan.get("measurement_reference"):
            for case in plan["cases"]:
                reuse_measurement(journal, case)
        journal.recover()
        stop_file(directory).unlink(missing_ok=True)  # Running again is the resume after a save point.
        models_used = models_of(plan)
        environment = {"runtime": runtime_info(), "models": {k: dataclasses.asdict(MODELS[k]) for k in models_used}}
        write_or_match(directory / "environment.json", environment)
        local = bool(plan.get("local_variant"))

        def load(key):
            options = ([{"weight_quantization": config["weight_quantization"],
                         "kv_cache_gpu_token_limit": config["kv_cache_gpu_token_limit"][key]}]
                       if local else [])
            model = create_backend("transformers", MODELS[key], config["devices"][key], config["dtype"], *options)
            ctl.verify_model_environment(directory / "environment" / (key + ".json"), model.metadata)
            warm = make_prompt(model.tokenizer, model.spec, "Return <answer>A</answer>.", False)
            model.generate(warm, config["answer_tokens"], 0, config["sampling"], answer_domain={"kind": "choice", "labels": ["A"]})
            return model

        if local:
            models = OneResident(load)
            stack.callback(models.close)
            finished = run_sequential(journal, plan, items, models, config, models_used, limit)
        else:
            models = {}
            for key in models_used:
                models[key] = load(key)
                stack.callback(models[key].close)
            executed, finished = 0, True
            for i, c in enumerate(plan["cases"]):
                if journal.get(c) is None:
                    if stop_requested(directory):
                        finished = False
                        break
                    if limit is not None and executed >= limit:
                        finished = False  # A bounded canary is resumable, not a completed cohort.
                        break
                    atomic_json(directory / "progress.json", {"index": i, "planned": len(plan["cases"]), "case": c, "at": ctl.now()})
                    one(journal, c, items[c["item_id"]], models, config)
                    executed += 1
        if finished:
            atomic_json(directory / "complete.json", {"records": len(plan["cases"]), "at": ctl.now()})
        elif stop_requested(directory):
            print("Stopped at a save point; run again to continue.", flush=True)


class OneResident:
    """Single GPU: at most one model is loaded. Swaps happen only between conditions,
    so load time never enters a request or condition wall time."""

    def __init__(self, load):
        self.load, self.key, self.model = load, None, None

    def __getitem__(self, key):
        if key != self.key:
            self.close()
            self.model, self.key = self.load(key), key
        return self.model

    def close(self):
        if self.model is not None:
            model, self.model, self.key = self.model, None, None
            model.close()


def dependencies_saved(journal, c, item):
    """A receiver condition reads its donor (and, for assisted, the identical cross) record."""
    if c["kind"] == "donor" or c["provider"] is None:
        return True
    if journal.get(condition(item, c["seed"], "donor", c["provider"], c["provider"])) is None:
        return False
    return (c["kind"] != "cross_assisted"
            or journal.get(condition(item, c["seed"], "cross", c["receiver"], c["provider"])) is not None)


def run_sequential(journal, plan, items, models, config, models_used, limit):
    """Run, in plan order, every condition the resident model can serve, then swap models."""
    pending = [(i, c) for i, c in enumerate(plan["cases"]) if journal.get(c) is None]
    current = pending[0][1]["receiver"] if pending else models_used[0]
    executed = stalled = 0
    while pending:
        remaining, progressed = [], False
        for i, c in pending:
            if c["receiver"] != current or not dependencies_saved(journal, c, items[c["item_id"]]):
                remaining.append((i, c))
                continue
            if limit is not None and executed >= limit:
                return False  # A bounded canary is resumable, not a completed cohort.
            if stop_requested(journal.path):
                return False  # Save point: every started condition is already saved.
            atomic_json(journal.path / "progress.json",
                        {"index": i, "planned": len(plan["cases"]), "case": c, "at": ctl.now(), "resident": current})
            one(journal, c, items[c["item_id"]], models, config)
            executed += 1
            progressed = True
        pending = remaining
        stalled = 0 if progressed else stalled + 1
        if pending and stalled >= len(models_used):
            raise ctl.IntegrityError("Conditions remain whose donor records can never be produced")
        current = models_used[(models_used.index(current) + 1) % len(models_used)]
    return True


def write_or_match(path, value):
    if path.exists() and read_json(path) != value:
        raise ctl.IntegrityError("Environment differs on resume: " + str(path))
    atomic_json(path, value)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["inputs", "prepare", "prepare-local", "run", "stop", "status", "audit"],
                        help="stop: ask a running study to save its current condition and exit")
    parser.add_argument("directory", type=Path)
    parser.add_argument("--previous", type=Path)
    parser.add_argument("--reuse-from", type=Path)
    parser.add_argument("--receiver-free-generation", action="store_true",
                        help="prepare: add cross_fg and self_fg with the solo full context policy")
    parser.add_argument("--limit", type=int, help="run: stop after this many new conditions, then resume normally")
    parser.add_argument("--inputs", type=Path, help="prepare-local: folder written by the inputs action")
    parser.add_argument("--config", type=Path, help="prepare-local: single-GPU local configuration")
    parser.add_argument("--datasets", nargs="+", choices=list(v.DATASETS),
                        help="inputs: datasets of the frozen cohort to rebuild (default: all)")
    args = parser.parse_args()
    directory = args.directory.resolve()
    if args.receiver_free_generation and args.action not in ("prepare", "prepare-local"):
        parser.error("--receiver-free-generation is a prepare option; run uses the frozen protocol")
    if args.limit is not None and (args.action != "run" or args.limit < 1):
        parser.error("--limit requires run and a positive number of new conditions")
    if args.action == "inputs":
        download_inputs(directory, args.datasets or list(v.DATASETS))
        print(directory, flush=True)
    elif args.action == "prepare-local":
        if not (args.inputs and args.config):
            parser.error("prepare-local requires --inputs and --config")
        plan = prepare_local(args.inputs.resolve(), args.config.resolve(), directory,
                             receiver_free_generation=args.receiver_free_generation)
        print(plan["fingerprint"], len(plan["cases"]), flush=True)
    elif args.action == "prepare":
        if not args.previous:
            parser.error("prepare requires --previous")
        plan = prepare(args.previous.resolve(), directory, args.reuse_from.resolve() if args.reuse_from else None,
                       receiver_free_generation=args.receiver_free_generation)
        print(plan["fingerprint"], len(plan["cases"]), flush=True)
    elif args.action == "run":
        run(directory, limit=args.limit)
    elif args.action == "stop":
        request_stop(directory)
        print("Stop requested; the run exits after saving its current condition.", flush=True)
    elif args.action == "audit":
        from .finishable_audit import audit
        result = audit(directory)
        atomic_json(directory / "audit.json", result)
        print(result["records"], "records checked of", result["planned"], flush=True)
    else:
        counts = Counter()
        for path in (directory / "records").glob("*.json"):
            row = read_json(path)
            c = row["condition"]
            counts[(c["dataset"], c["kind"], c["receiver"], row["status"])] += 1
        print(json.dumps([[*k, n] for k, n in sorted(counts.items())]))


if __name__ == "__main__":
    main()
