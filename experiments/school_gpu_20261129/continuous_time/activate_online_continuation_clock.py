"""Connect verified donor timings to the queued AIME continuation's paired report."""
import argparse
import fcntl
import os
from pathlib import Path
import sys
from types import SimpleNamespace

from activate_offline_intervals import encoded, h, put, read

HERE = Path(__file__).resolve().parent
NAME = "online_continuation_clock.py"
ANCHOR = "        past.write(after,cand)"
HOOK = """        if (phase == 'fixed_receiver_on' and method == 'online' and arm == 'on'
                and item['dataset'] == 'aime2025' and cand.get('timing') == 'no_historical_token_clock'):
            from online_continuation_clock import donor_interval
            measured = donor_interval(sys.modules[__name__], instance, item, provider, level,
                                      source_ref, ids, n, cut)
            cand.update(measured, seconds=measured['donor_seconds'] + cand['receiver_seconds'],
                        timing='measured_donor_prefix_plus_continuation_receiver')
"""
REPORT_ANCHOR = "cut_status=pair['status'],action=pair['action'],original_record=r['row_digest'])"
REPORT = """cut_status=pair['status'],action=pair['action'],original_record=r['row_digest'],
                    cut_time_basis=pair.get('timing'),cut_donor_seconds=pair.get('donor_seconds'),
                    cut_donor_clock=pair.get('donor_clock_record'))"""


def replace_one(data, old, new):
    text = data.decode()
    if text.count(old) != 1:
        raise ValueError("school release differs from the reviewed code")
    return text.replace(old, new).encode()


def check_saved_clocks(root, audit):
    from online_continuation_clock import donor_interval, preanswer_jobs
    from transformers import AutoTokenizer

    datasets, configs, _, signature = audit.base.setup()
    items = {item["id"]:item for item in datasets["aime2025"]}
    models = {}
    for key in audit.study.MODEL_KEYS:
        spec = audit.study.MODELS[key]
        tokenizer = AutoTokenizer.from_pretrained(spec.repo, revision=spec.revision,
                                                  local_files_only=True, trust_remote_code=False)
        models[key] = SimpleNamespace(spec=spec, tokenizer=tokenizer)
    runner = SimpleNamespace(root=audit.N, store=audit.study.Files(audit.N, signature),
                             models=models, configs=configs)
    clock = root / "aime-continuous-time-1130-v1"
    counts = dict(reviewed_cuts=0, with_original_clock=0, needs_donor_time=0, reused_and_verified=0,
                  awaiting_direct_measurement=0)
    for key, job in preanswer_jobs(clock / "all-plan.json").items():
        _, _, ident, _, provider, _, cap, _, ref = key
        item = items[ident]
        ids, ticks = audit.get_source(runner, "online", item, provider, cap, ref)
        counts["reviewed_cuts"] += 1
        if ticks is not None:
            counts["with_original_clock"] += 1
            continue
        counts["needs_donor_time"] += 1
        path = clock / "results" / (audit.digest(["aime-continuous-1", job]) + ".json.gz")
        row = audit.past.raw_file(path) if path.is_file() else {}
        if row.get("state") != "measured":
            counts["awaiting_direct_measurement"] += 1
            continue
        # With a CPU-only model this check cannot silently do any new inference.
        matched = donor_interval(audit, runner, item, provider, cap, ref, ids, job["budget"], row["transmitted_text"])
        audit.require(matched["donor_clock_record"] == row["record_digest"], "unexpected donor clock")
        counts["reused_and_verified"] += 1
    return counts


def activate(root):
    overlay = root / "paired-dispatch-1130-r1"
    school = root / "b-only-1130-v1"
    backup = root / "continuation-clock-1202-v1"
    backup.mkdir(exist_ok=True)
    sys.path.insert(0, str(overlay))
    from deployment import verify
    module, manifest = overlay / NAME, overlay / "release.json"
    runtime, report = overlay / "runtime_audit.py", overlay / "records_report.py"
    source = (HERE / NAME).read_bytes()
    receipt = backup / "activation.json"
    with (backup / "install.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        release = verify()
        if receipt.exists():
            saved = read(receipt)
            if h(module.read_bytes()) != h(source) or HOOK not in runtime.read_text() or REPORT not in report.read_text():
                raise ValueError("the registered continuation clock has changed")
            return saved
        state = read(school / "status.json")
        os.kill(state["pid"], 0)
        if state["state"] != "running" or state["stage"] != "aime_wall_all" or module.exists():
            raise ValueError("school is not in the expected preceding measurement")
        if (root / "bidirectional-followup-integrity-v7/priority-1129/stages/fixed_receiver_on/paired-results.csv").exists():
            raise ValueError("continuation results already exist")
        sys.path.insert(0, str(school))
        import b_only_run
        audit, _, _ = b_only_run.bind()
        checked = check_saved_clocks(root, audit)
        original = {p: p.read_bytes() for p in (runtime, report, manifest)}
        changed = {
            runtime: replace_one(original[runtime], ANCHOR, HOOK + ANCHOR),
            report: replace_one(original[report], REPORT_ANCHOR, REPORT),
            module: source,
        }
        for path, data in changed.items():
            compile(data, str(path), "exec")
        for path, data in original.items():
            put(backup / path.name, data)
        try:
            for path, data in changed.items():
                put(path, data)
                release["overlay"][path.name] = h(data)
            put(manifest, encoded(release))
            verify()
            check = read(school / "status.json")
            if (check["pid"], check["stage"]) != (state["pid"], state["stage"]):
                raise RuntimeError("school stage changed during installation")
            result = dict(active_release=h(manifest.read_bytes()), parent_release=h(original[manifest]),
                          pid=state["pid"], current_stage=state["stage"], applied_to="fixed_receiver_on",
                          method="online", dataset="aime2025",
                          time_basis="measured_donor_prefix_plus_continuation_receiver", checked=checked)
            put(receipt, encoded(result))
            return result
        except BaseException:
            for path, data in original.items():
                put(path, data)
            module.unlink(missing_ok=True)
            verify()
            raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    print(activate(parser.parse_args().root.resolve()))
