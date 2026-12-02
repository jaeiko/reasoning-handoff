from contextlib import nullcontext
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace as NS

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/school_gpu_20261129/continuous_time"))
from online_continuation_clock import donor_interval


def example(tmp_path, state="measured"):
    def digest(value):
        return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()

    def require(ok, message):
        if not ok:
            raise ValueError(message)

    def read(path):
        return json.loads(path.read_bytes())

    def save(path, row):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(dict(row, record_digest=digest(row))))

    folder = tmp_path / "aime-continuous-time-1130-v1"
    folder.mkdir()
    key = ["aime_online", "online", "aime/1", 17, "p", "r", 8192, "off_B", "ref"]
    job = dict(arm="off_B", kinds=["preanswer"], source_key=key, available=True,
               budget=2, cut_sha=digest("ab"))
    version = "aime-continuous-1"
    (folder/"all-plan.json").write_text(json.dumps(dict(version=version, jobs=[job])))
    stage = dict(model="p", seed=11, prompt="question", generation={"ids":[1,2]})
    record = dict(version=version, state=state, job=job, configuration_sha256=digest({"a":3}),
                  donor_stages=[stage], transmitted_text="ab", donor_seconds=2.5, seconds=20,
                  marks={"start": 500, "donor_stop": 2_500_000_500})
    path = folder/"results"/(digest([version, job])+".json.gz")
    save(path, record)
    calls = []

    def thought(journal, model, item, seed, config, n, start, name):
        calls.append(n)
        journal.active = {"stages":[stage]}
        return {"output":{"ids":[1,2]}, "text":"ab"}

    audit = NS(ROOT=tmp_path/"paired-dispatch", sha=digest, digest=digest, require=require,
               past=NS(raw_file=read, save_trial=save), preserve=lambda model:nullcontext(),
               study=NS(other=lambda provider:"r",case_seed=lambda *args:11,Request=NS),
               ctl=NS(think_prompt=lambda *args:"question",thought=thought), question_prompt=lambda *args:"q",
               leaf=lambda name, key, suffix:tmp_path/"paired-dispatch"/name/(digest(key)+suffix))
    model = NS(tokenizer=None, spec=None, device="cuda", torch=NS(cuda=NS(synchronize=lambda device:None)))
    instance = NS(models={"p":model}, configs={"aime2025":{"a":3}})
    arguments = (audit, instance, {"id":"aime/1","dataset":"aime2025"}, "p", 8192, "ref", [1,2,3], 2, "ab")
    return arguments, path, calls


def test_reuses_only_the_matched_donor_not_the_off_receiver(tmp_path):
    args, _, calls = example(tmp_path)
    result = donor_interval(*args)
    assert result["donor_seconds"] == 2.5 and result["donor_clock_record"] and not calls


@pytest.mark.parametrize("wrong", ["prefix", "tokens", "seed", "prompt", "clock"])
def test_mismatched_donor_is_rejected(tmp_path, wrong):
    args, path, _ = example(tmp_path)
    row = json.loads(path.read_bytes())
    if wrong == "prefix":
        row["transmitted_text"] = "aa"
    elif wrong == "tokens":
        row["donor_stages"][0]["generation"]["ids"] = [1,3]
    elif wrong in ("seed", "prompt"):
        row["donor_stages"][0][wrong] = "other"
    else:
        row["donor_seconds"] = 20
    path.write_text(json.dumps(row))
    with pytest.raises(ValueError, match="unmatched donor interval"):
        donor_interval(*args)


def test_missing_measurement_times_only_the_donor_and_reuses_it_on_retry(tmp_path):
    args, _, calls = example(tmp_path, "different_donor_output")
    first = donor_interval(*args)
    assert first["donor_seconds"] > 0 and "continuation_donor_clocks" in first["donor_clock_file"]
    assert donor_interval(*args) == first and calls == [2]
