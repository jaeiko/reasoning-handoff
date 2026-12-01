"""Apply the offline baseline and launch-order amendment without stopping a running GPU worker."""
import argparse
import fcntl
import os
from pathlib import Path
import subprocess
import sys

from activate_offline_intervals import encoded, h, put, read
from school_phase_order import ORDER

HERE = Path(__file__).resolve().parent
PARENT = "aa763723db03a237b5f75d47c9ec0b13794a11f6127c5b2151c0a6eb4125e1d4"
FILES = ("offline_intervals.py","offline_interval_report.py","receiver_self_ratio.py",
         "school_phase_order.py","school_token_ratios.py","activate_offline_intervals.py")


def activate(root):
    active = root/"paired-dispatch-1130-r1"
    school = root/"b-only-1130-v1"
    dest = root/"protocol-audit-1201-v1"
    dest.mkdir(exist_ok=True)
    sys.path.insert(0,str(active))
    from deployment import verify
    with (dest/"install.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        manifest, worker = active/"release.json", active/"worker.py"
        files = {n:(HERE/n).read_bytes() for n in FILES}
        hashes = {n:h(data) for n,data in files.items()}
        release = verify()
        if (dest/"activation.json").is_file():
            saved = read(dest/"activation.json")
            if saved["files"] != hashes or saved["active_release"] != h(manifest.read_bytes()):
                raise ValueError("the applied protocol amendment differs")
            return saved
        state = read(school/"status.json")
        os.kill(state["pid"],0)
        if state["stage"] != "aime_wall_all" or h(manifest.read_bytes()) != PARENT:
            raise ValueError("active GPU phase or parent release changed")
        if (root/"bidirectional-followup-integrity-v7"/"stages"/"offline_timed"/"paired-results.csv").exists():
            raise ValueError("offline results already exist")
        old = {p:p.read_bytes() if p.is_file() else None for p in (manifest,worker,*(active/n for n in FILES))}
        s = old[worker].decode()
        anchors = {
            "phase=sys.argv[1]": "phase=sys.argv[1]\nfrom school_phase_order import enter\nenter(ROOT.parent, phase)",
            "        install_offline_intervals(audit, reports)":
            "        install_offline_intervals(audit, reports)\n        from receiver_self_ratio import install as install_self_ratio\n        install_self_ratio(audit, reports)\n        from school_token_ratios import install as install_token_ratios\n        install_token_ratios(audit)"
        }
        for mark, replacement in anchors.items():
            if s.count(mark) != 1:
                raise ValueError("active worker entry point changed")
            s = s.replace(mark,replacement)
        for name,content in {**files,"worker.py":s.encode()}.items():
            compile(content,name,"exec")
        for path,data in old.items():
            if data is not None:
                put(dest/("before-"+path.name),data)
        try:
            for name,data in files.items():
                put(active/name,data)
            put(worker,s.encode())
            release["overlay"].update(hashes)
            release["overlay"]["worker.py"] = h(worker.read_bytes())
            put(manifest,encoded(release))
            verify()
            subprocess.run([sys.executable,str(school/"b_only_run.py"),"check"],cwd=school,check=True)
            # Validate the actual receiver chat templates, with the schools' pinned tokenizers.
            cpu_check = HERE/"check_school_prompts.py"
            subprocess.run([sys.executable,str(cpu_check),str(root)],check=True)
            after = read(school/"status.json")
            if (after["stage"],after["pid"]) != (state["stage"],state["pid"]):
                raise RuntimeError("the live clock worker changed during activation")
            saved = dict(active_release=h(manifest.read_bytes()), parent=PARENT, files=hashes,
                         stage=after["stage"], pid=after["pid"], effective_order=list(ORDER),
                         offline_boundary="floor(full original trace tokens * percent / 100)",
                         offline_same_receiver_ratio=dict(items=100,models=2,ratios=[25,50,75,100],
                            slots=800, answer="off_B", exposure=["original","screened"],
                            reuse_for_ordinary_continuation=True))
            put(dest/"activation.json",encoded(saved))
            return saved
        except BaseException:
            for path,data in old.items():
                if data is None:
                    path.unlink(missing_ok=True)
                else:
                    put(path,data)
            verify()
            raise


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("queue_root",type=Path)
    print(activate(parser.parse_args().queue_root))
