"""Insert two serial timing jobs while leaving the original seven phases and their locks intact."""

import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
AUDIT = HERE.parent / "paired-dispatch-1130-r1"
sys.path.insert(0, str(AUDIT))
from deployment import Q, R, cmd, verify  # noqa: E402 (school release paths must be bound before import)

verify()
sys.path[:0] = [str(R), str(Q)]
import preanswer_supervisor as previous  # noqa: E402 (school release paths must be bound before import)

school = previous.original
dispatch = school.retry


def timed(mode, env):
    with (HERE / "measurement.log").open("a") as log:
        result = subprocess.run(
            [sys.executable, "-u", str(HERE / "measure.py"), mode],
            env=env,
            cwd=HERE,
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
        )
    previous.write(HERE / (mode + "-exit.json"), dict(exit=result.returncode, at=previous.now()))
    # A timing failure must remain visible without blocking independent experiments.
    return result.returncode


def route(argv, stage, cwd, env):
    if stage == "aime_online":
        school.state("running", stage="aime_wall_pilot", next_original=stage)
        timed("pilot", env)
    if stage == "offline_timed":
        school.state("running", stage="aime_wall_all", next_original=stage)
        timed("all", env)
    if stage in school.ORDER[:-1]:
        argv = cmd(stage)
    elif stage == "resume_judge":
        argv = cmd(stage) + [str(school.base.MAIN)]
    return dispatch(argv, stage, cwd, env)


if __name__ == "__main__":
    school.retry = route
    previous.run()
