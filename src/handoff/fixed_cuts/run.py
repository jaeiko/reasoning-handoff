"""Run fixed-token and fixed-fraction receiver continuations."""

import argparse
from contextlib import ExitStack
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from ..backend import create_backend
from ..controlled import sha
from ..core import MODELS, atomic_json, digest, make_prompt, read_json
from ..data import load_items, prepare as fetch_dataset
from ..runner import code_hash, locked, runtime_info
from .cohort import COHORT, CONFIG, MODELS_AT_SOURCE, ORIGINAL_REVISION, SELECTION_SEED
from .exposure import DETECTOR_VERSION
from .study import CAPS, DATA, MODEL_KEYS, OFF, RATIOS, Study, require

ROOT = Path(__file__).resolve().parent
ARMS = (*OFF, "on")


def validated_inputs(directory):
    items = {}
    for ds, reference in COHORT.items():
        path = directory / (ds + ".jsonl")
        require(
            sha(path) == reference["sha256"],
            "Original school questions, choices, order or answers differ: " + ds,
        )
        group = load_items(path)
        metadata = read_json(str(path) + ".meta.json")
        source = metadata["source"]
        require(
            all(source[field] == reference[field] for field in ("repo", "revision", "split"))
            and metadata["selection_seed"] == SELECTION_SEED
            and metadata["count"] == len(group) == reference["n"]
            and metadata["ids"] == [x["id"] for x in group]
            and metadata["content_sha256"] == digest(group)
            and digest(group) == reference["content_digest"],
            "Dataset provenance differs: " + ds,
        )
        items[ds] = group
    return items


def prepare(root):
    directory = root / "inputs"
    if not (root / "protocol.json").exists():
        require(
            not any(
                (root / key).exists()
                for key in ("sources", "results", "controls", "environment.json")
            ),
            "This output directory has records without its original protocol",
        )
    if directory.exists():
        items = validated_inputs(directory)
    else:
        with TemporaryDirectory(dir=root) as temp:
            staging = Path(temp) / "inputs"
            for ds, reference in COHORT.items():
                fetch_dataset(
                    ds, staging / (ds + ".jsonl"), reference["n"], SELECTION_SEED, "pilot"
                )
            items = validated_inputs(staging)
            os.replace(staging, directory)
    configs = {ds: CONFIG for ds in DATA}
    plan = dict(
        cohort=COHORT,
        download_metadata={ds: sha(directory / (ds + ".jsonl.meta.json")) for ds in DATA},
        item_ids={ds: [r["id"] for r in items[ds]] for ds in DATA},
        selection_seed=SELECTION_SEED,
        generation_seed=17,
        exposure_detector_version=DETECTOR_VERSION,
        configs=configs,
        models=MODELS_AT_SOURCE,
        allowed_arms=ARMS,
        online_caps=CAPS,
        offline_percentages=RATIOS,
        original_school_revision=ORIGINAL_REVISION,
        core_source_digest=code_hash(),
        implementation={f.name: sha(f) for f in sorted(ROOT.glob("*.py"))},
    )
    signature = digest(plan)
    path = root / "protocol.json"
    if path.exists():
        stored = read_json(path)
        require(
            stored["fingerprint"] == signature == digest(stored["plan"]),
            "Run code, data or configuration changed",
        )
    else:
        atomic_json(path, dict(plan=plan, fingerprint=signature))
    return items, configs, signature


def measure(study, items, canary, compare_off=False):
    arms = ARMS if compare_off else ("on",)
    out = study.root / (
        ("canary-report" if canary else "report") + ("-off-on" if compare_off else "")
    )
    out.mkdir(exist_ok=True)
    recorded = []
    study.write_progress(out, recorded)
    try:
        for ds in DATA:
            selected = items[ds][:1] if canary else items[ds]
            for item in selected:
                # Use the two freshly measured solos as both donor sources and receiver baselines.
                for model in MODEL_KEYS:
                    study.source(item, model, "offline", "full")
                for provider in MODEL_KEYS:
                    for method, cuts in (("online", CAPS[ds]), ("offline", RATIOS)):
                        rows = study.standard_rows("fixed", method, item, provider, cuts, arms)
                        for cut in cuts:
                            group = [r for r in rows if r["level"] == cut]
                            require(
                                {r["arm"] for r in group} == set(arms)
                                and len({r["source_ref"] for r in group}) == 1,
                                "즉답과 이어 쓰기에 서로 다른 제공 풀이가 연결됐습니다.",
                            )
                        recorded.extend(study.add_controls(rows, item))
                study.write_progress(out, recorded, finished=False)
        n_items = sum(min(1, len(group)) if canary else len(group) for group in items.values())
        require(
            len(recorded) == n_items * 2 * 7 * len(arms), "문항·방향·전달 시점 수가 일치하지 않습니다."
        )
    except Exception as error:
        study.write_progress(out, recorded, error=error)
        raise
    status = study.write_progress(out, recorded, finished=True)
    if not status["finished"]:
        missing = [
            f"{g['dataset']} {g['provider']}→{g['receiver']} {g['method']} {g['cut']} {g['arm']} "
            f"(전달 {g['delivered']}/{g['attempted']}, 유효 응답 {g['valid']})"
            for g in status["coverage"] if not g["valid"]
        ]
        raise RuntimeError("시도 집계 종료. 유효한 이식 비교가 없는 조건: " + ", ".join(missing))
    print(
        "완료",
        out,
        "이식 시도",
        len(recorded),
        "그중 추론 켜기",
        sum(r["arm"] == "on" for r in recorded),
    )


def run(root, canary, items, configs, signature, compare_off=False, one_gpu=False):
    reference = MODELS_AT_SOURCE
    config = configs["aime2025"]
    with ExitStack() as resources:
        models = {}
        for key in MODEL_KEYS:
            model = create_backend(
                "transformers",
                MODELS[key],
                ("cuda:0" if one_gpu else config["devices"][key]),
                config["dtype"],
            )
            resources.callback(model.close)
            require(
                all(
                    model.metadata[f] == reference[key][f]
                    for f in ("repo", "revision", "model", "dtype")
                ),
                "기존 실험의 Qwen 가중치 또는 정밀도와 다릅니다.",
            )
            models[key] = model
        environment = dict(
            runtime=runtime_info(),
            models={
                k: {field: v for field, v in m.metadata.items() if field != "load_seconds"}
                for k, m in models.items()
            },
        )
        env_file = root / "environment.json"
        if env_file.exists():
            require(
                digest(read_json(env_file)) == digest(environment),
                "이 결과 폴더의 실행 환경이 바뀌었습니다.",
            )
        else:
            atomic_json(env_file, environment)
        for model in models.values():
            warm = make_prompt(model.tokenizer, model.spec, "Return <answer>A</answer>.", False)
            model.generate(
                warm,
                config["answer_tokens"],
                0,
                config["sampling"],
                answer_domain={"kind": "choice", "labels": ["A"]},
            )
        study = Study(root, configs, signature, models)
        measure(study, items, canary, compare_off)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "canary", "run"))
    parser.add_argument("results", type=Path)
    parser.add_argument(
        "--compare-off",
        action="store_true",
        help="같은 원문을 받은 두 즉답 조건도 측정해 세 조건을 비교합니다.",
    )
    parser.add_argument(
        "--one-gpu",
        action="store_true",
        help="두 모델을 모두 첫 GPU에 올립니다. 전체 가중치와 긴 문맥이 들어가는 GPU가 필요합니다.",
    )
    args = parser.parse_args()
    with locked(args.results):
        prepared = prepare(args.results)
        print("AIME 30, MMLU-Pro 70 / seed 17 / 4B→8B, 8B→4B / 추론 켜기 최대 1,400건", flush=True)
        if args.action != "prepare":
            run(
                args.results,
                args.action == "canary",
                *prepared,
                compare_off=args.compare_off,
                one_gpu=args.one_gpu,
            )
