"""Run ordinary continuation before the first ten-step worker in the already-running supervisor."""
import json
from pathlib import Path
import subprocess
import sys

from activate_offline_intervals import encoded, put

ORDER = ("aime_online","offline_timed","mmlupro_online_off","fixed_receiver_on",
         "ten_steps","steps_receiver_on","resume_judge")


def ready(path, expected):
    if not path.is_file():
        return False
    st = json.loads(path.read_bytes())
    if not st.get("finished"):
        return False
    if st.get("rows") != expected:
        raise ValueError(f"wrong completed coverage in {path}")
    return True


def enter(root, phase, run=subprocess.run):
    if phase not in ORDER:
        return
    amended = root/"protocol-audit-1201-v1"
    school = root/"b-only-1130-v1"
    base = root/"bidirectional-followup-integrity-v7"
    if phase == "ten_steps":
        path = base/"priority-1129"/"stages"/"fixed_receiver_on"/"status.json"
        if not ready(path, 1400):
            for stage, n in (("aime_online",180),("offline_timed",800),("mmlupro_online_off",420)):
                if not ready(base/"stages"/stage/"status.json", n):
                    raise RuntimeError(f"ordinary immediate-answer phase incomplete: {stage}")
            run([sys.executable,"-u",str(school/"b_only_run.py"),"phase","fixed_receiver_on"],
                cwd=school, check=True)
        if not ready(path, 1400):
            raise RuntimeError("ordinary continuation must finish before ten steps")
    put(amended/"current-physical-phase.json",encoded({"phase":phase,"order":ORDER}))
