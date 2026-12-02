"""Upgrade the pending choice screening, recording every changed boundary before dispatch."""
from collections import Counter
import fcntl
import os
from pathlib import Path
import sys

from activate_offline_intervals import encoded, h, put, read
from choice_context import refine

HERE = Path(__file__).resolve().parent
V2_SHA = "464da35e02a347de21d6b7f0f525194faa0b7c40ea22c1afa276bd6b804dc066"
HOOK = b"    return result\n\n\ndef install(a,reports):"
NEW = b"    from choice_context import refine\n    return refine(text, result)\n\n\ndef install(a,reports):"


def review(a, items, old_decision):
    rows = []
    for item in items:
        for provider in a.study.MODEL_KEYS:
            receiver = a.study.other(provider)
            for cap in a.study.CAPS["mmlupro"]:
                cond = a.ctl.case(item, 17, "online", receiver, 0, provider, donor_budget=cap)
                cond["answer_transition"] = "stop_instruction"
                original = a.past.raw_file(a.base.ARCHIVE / "mmlupro/records" / (a.digest(cond) + ".json"))
                a.require(original["condition"] == cond, "different MMLU archive condition")
                text = original["transferred_text"]
                v2 = old_decision(text, item, a.exposure_audit)
                v3 = refine(text, v2)
                differences = sorted({e["context"] for e in v3["evidence"]
                                      if e["start_char"] == v2["cut_char"] and v2["cut_char"] != v3["cut_char"]})
                rows.append(dict(item=item["id"], provider=provider, receiver=receiver, cap=cap,
                                 archived_record=original["record_digest"], sent_sha=a.sha(text),
                                 old=v2["cut_char"], new=v3["cut_char"], contexts=differences))
    return rows


def activate(root):
    active = root / "paired-dispatch-1130-r1"
    school = root / "b-only-1130-v1"
    log = root / "choice-review-1202-v1"
    log.mkdir(exist_ok=True)
    sys.path[:0] = [str(active), str(school)]
    from deployment import verify
    from future_checks import future_decision
    import b_only_run

    impl = active / "choice_context.py"
    scanner = active / "future_checks.py"
    manifest = active / "release.json"
    receipt = log / "activation.json"
    source = (HERE / impl.name).read_bytes()
    with (log / "install.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        release = verify()
        if receipt.exists():
            if h(impl.read_bytes()) != h(source) or NEW not in scanner.read_bytes():
                raise ValueError("choice screening differs from the installed release")
            return read(receipt)
        previous = scanner.read_bytes()
        if impl.exists() or h(previous) != V2_SHA or previous.count(HOOK) != 1:
            raise ValueError("unexpected school choice scanner")
        state = read(school / "status.json")
        os.kill(state["pid"], 0)
        if (state["state"], state["stage"]) != ("running", "aime_wall_all"):
            raise ValueError("the pending choice stages may have started")
        a, _, _ = b_only_run.bind()
        if any(read(p)["key"][2].startswith("mmlupro/") for p in (active / "decisions").glob("*.json")):
            raise ValueError("there are already frozen MMLU decisions to reconcile")
        data = a.base.setup()[0]
        rows = review(a, data["mmlupro"], future_decision)
        if len(rows) != 420 or len({(r["item"],r["provider"],r["cap"]) for r in rows}) != 420:
            raise ValueError("incomplete MMLU archive")
        updated = previous.replace(HOOK, NEW)
        compile(updated, str(scanner), "exec")
        orig_manifest = manifest.read_bytes()
        put(log / "v2-scanner.py", previous)
        put(log / "v2-release.json", orig_manifest)
        put(log / "all-boundaries.json", encoded(rows))
        try:
            put(impl, source)
            put(scanner, updated)
            release["overlay"].update({impl.name:h(source), scanner.name:h(updated)})
            put(manifest, encoded(release))
            verify()
            # Load the installed entry point and independently check it on all archived packets.
            import importlib
            installed = importlib.reload(sys.modules["future_checks"])
            restored = review(a, data["mmlupro"], installed.future_decision)
            if [r["old"] for r in restored] != [r["new"] for r in rows]:
                raise ValueError("installed and reviewed cuts disagree")
            state_now = read(school / "status.json")
            if (state_now["pid"],state_now["stage"]) != (state["pid"],state["stage"]):
                raise ValueError("the GPU changed stage during installation")
            changed = [r for r in rows if r["old"] != r["new"]]
            result = dict(time=a.study.now(), pid=state["pid"], release=h(manifest.read_bytes()),
                          original_packets=len(rows), changed=len(changed), distinct_items=len({r["item"] for r in changed}),
                          old_candidates=sum(r["old"] is not None for r in rows),
                          new_candidates=sum(r["new"] is not None for r in rows),
                          contexts=dict(Counter(c for r in changed for c in r["contexts"])))
            put(receipt, encoded(result))
            return result
        except BaseException:
            put(scanner, previous)
            put(manifest, orig_manifest)
            impl.unlink(missing_ok=True)
            verify()
            raise


if __name__ == "__main__":
    print(activate(Path(sys.argv[1]).resolve()), flush=True)
