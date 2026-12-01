"""Queue the UTF-8 timing retry after the current clock worker has released the GPUs."""
import argparse
import fcntl
import importlib.util
import os
from pathlib import Path
import subprocess
import sys

from activate_offline_intervals import encoded, h, put, read

HERE = Path(__file__).resolve().parent
MARK = '    orig=audit.study.Study.write_progress'
NAME = "measure-verified-online-prefix.py"


def activate(root):
    overlay = root / "paired-dispatch-1130-r1"
    clock_dir = root / "aime-continuous-time-1130-v1"
    school = root / "b-only-1130-v1"
    backup = root / "online-prefix-retry-1201-v1"
    backup.mkdir(exist_ok=True)
    sys.path.insert(0, str(overlay))
    from deployment import verify

    code = (HERE / "measure.py").read_bytes()
    digest = h(code)
    receipt = backup / "activation.json"
    target = clock_dir / NAME
    worker = overlay / "worker.py"
    manifest = overlay / "release.json"
    hook = (
        "    if phase == 'offline_timed':\n"
        "        import hashlib, subprocess\n"
        f"        retry_clock = ROOT.parent / '{clock_dir.name}' / '{NAME}'\n"
        f"        audit.require(hashlib.sha256(retry_clock.read_bytes()).hexdigest() == '{digest}', "
        "'the reviewed timing retry changed')\n"
        "        subprocess.run([sys.executable, '-u', str(retry_clock), 'repair'], check=True)\n"
    )
    with (backup / "install.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        release = verify()
        if receipt.exists():
            existing = read(receipt)
            if (existing["clock_sha"] != digest or h(target.read_bytes()) != digest
                    or hook not in worker.read_text()):
                raise ValueError("a different prefix retry is installed")
            return existing
        state = read(school / "status.json")
        os.kill(state["pid"], 0)
        parent = read(root / "offline-intervals-1201-v1" / "activation.json")
        before, old_worker = manifest.read_bytes(), worker.read_bytes()
        if (state["stage"] != "aime_wall_all" or state["state"] != "running"
                or h(before) != parent["active_release"] or h(old_worker) != parent["worker"]
                or old_worker.decode().count(MARK) != 1 or target.exists()):
            raise ValueError("the expected live online worker and queued offline release changed")
        changed = old_worker.decode().replace(MARK, hook + MARK).encode()
        compile(code, str(target), "exec")
        compile(changed, str(worker), "exec")
        put(backup / "parent-release.json", before)
        put(backup / "parent-worker.py", old_worker)
        try:
            put(target, code)
            put(worker, changed)
            release["overlay"]["worker.py"] = h(changed)
            put(manifest, encoded(release))
            verify()
            subprocess.run([sys.executable, str(school / "b_only_run.py"), "check"],
                           cwd=school, check=True)
            # Confirm the real saved packet with the pinned CPU tokenizer using the
            # same cut and request verification as the resumed GPU trial.
            sys.path.insert(0, str(school))
            import b_only_run
            from transformers import AutoTokenizer
            audit, _, _ = b_only_run.bind()
            spec = importlib.util.spec_from_file_location("verified_prefix_clock", target)
            clock = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(clock)
            jobs = read(clock_dir / "all-plan.json")["jobs"]
            job = next(j for j in jobs if j["item"] == "aime2025/test/13"
                       and j["provider"] == "qwen3_8b" and j["cap"] == 8192 and j["arm"] == "off_B"
                       and "original" in j["kinds"] and "preanswer" in j["kinds"])
            data, _, _, fingerprint = audit.base.setup()
            item = next(it for it in data["aime2025"] if it["id"] == job["item"])
            ref = clock.reference(audit, audit.study.Files(audit.N, fingerprint), item, job)
            model = audit.study.MODELS[job["provider"]]
            tok = AutoTokenizer.from_pretrained(model.repo, revision=model.revision,
                                                local_files_only=True, trust_remote_code=False)
            fixed = audit.ctl.cut_trace(ref["ids"], tok, 1.0, "token")
            if (len(ref["ids"]) != 8192 or fixed["tokens"] != ref["prefix_tokens"]
                    or fixed["tokens"] != 8191 or clock.sha(fixed["text"]) != ref["text_sha"]
                    or fixed["token_ids"] != ref["ids"][:8191] or fixed["text"] not in ref["prompt"]):
                raise ValueError("the real donor tokens did not reproduce the archived receiver input")
            active = read(school / "status.json")
            if (active["pid"], active["stage"]) != (state["pid"], state["stage"]):
                raise RuntimeError("live stage changed during installation")
            result = dict(at=audit.study.now(), pid=active["pid"], live_stage=active["stage"],
                          next="after online clock, before offline inference",
                          parent_release=h(before), active_release=h(manifest.read_bytes()),
                          clock_sha=digest, worker=h(changed), preflight="verified",
                          item=item["id"], provider=job["provider"], cap=job["cap"],
                          generated=len(ref["ids"]), transmitted=fixed["tokens"],
                          saved_plan_jobs=len(jobs))
            put(receipt, encoded(result))
            return result
        except BaseException:
            put(worker, old_worker)
            put(manifest, before)
            target.unlink(missing_ok=True)
            verify()
            raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("queue_root", type=Path)
    print(activate(parser.parse_args().queue_root))
