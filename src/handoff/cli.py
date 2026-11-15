import argparse
import dataclasses
import json

from .analyze import analyze_truncation
from .core import MODELS, atomic_json
from .data import BBH_TASKS, HF_DATA, prepare
from .preflight import preflight
from .report import export_review, summarize
from .runner import doctor, run


def main(argv=None):
    parser = argparse.ArgumentParser(description="Qwen·Gemma 추론 전달 실험")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("doctor", help="서버·CUDA·라이브러리 확인")
    sub.add_parser("models", help="검증한 모델과 고정 revision 출력")
    check = sub.add_parser("preflight", help="가중치 다운로드 전 CUDA·패키지·템플릿 점검")
    check.add_argument("--config", required=True)
    check.add_argument("--provider", choices=MODELS)
    check.add_argument("--receiver", choices=MODELS)
    check.add_argument("--output", default="runs/environment/preflight.json")
    data = sub.add_parser("prepare", help="자료 다운로드 및 문항 ID 고정")
    data.add_argument("--dataset", choices=["bbh", "logiqa", *HF_DATA], required=True)
    data.add_argument("--task", choices=BBH_TASKS)
    data.add_argument("--partition", choices=["pilot", "evaluation"], required=True)
    data.add_argument("--limit", type=int, default=10)
    data.add_argument("--seed", type=int, default=20261022)
    data.add_argument("--output", required=True)
    execution = sub.add_parser("run", help="단독·전달·온라인 실행")
    execution.add_argument("--config", required=True)
    execution.add_argument("--data", required=True)
    execution.add_argument("--output", required=True)
    execution.add_argument("--backend", choices=["mock", "transformers"], default="transformers")
    execution.add_argument("--stage", choices=["all", "solo", "handoff", "online"], default="all")
    execution.add_argument("--model", choices=MODELS)
    execution.add_argument("--provider", choices=MODELS)
    execution.add_argument("--receiver", choices=MODELS)
    report = sub.add_parser("summarize", help="문제 단위 대응 비교")
    report.add_argument("directory")
    report.add_argument("--allow-synthetic", action="store_true")
    review = sub.add_parser("export-review", help="수동 검토표 내보내기")
    review.add_argument("directory")
    trunc = sub.add_parser("analyze-truncation", help="length 중단 기록 자동 분류")
    trunc.add_argument("directory")
    trunc.add_argument("--output", default=None, help="출력 디렉터리 (기본: directory/analysis/)")
    trunc.add_argument("--condition", default=None, help="조건 필터 (예: solo_on)")
    trunc.add_argument("--receiver", default=None, help="수신 모델 필터 (예: qwen35_2b)")
    args = parser.parse_args(argv)
    if args.command == "doctor":
        result = doctor()
    elif args.command == "preflight":
        result = preflight(args.config, args.provider, args.receiver)
        atomic_json(args.output, result)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        if not result["ready"]:
            raise SystemExit(2)
        return
    elif args.command == "models":
        result = [dataclasses.asdict(m) for m in MODELS.values()]
    elif args.command == "prepare":
        result = prepare(
            args.dataset, args.output, args.limit, args.seed, args.partition, args.task
        )
    elif args.command == "run":
        result = run(
            args.config,
            args.data,
            args.output,
            args.backend,
            args.stage,
            args.model,
            args.provider,
            args.receiver,
        )
    elif args.command == "summarize":
        result = summarize(args.directory, args.allow_synthetic)
    elif args.command == "export-review":
        result = export_review(args.directory)
    else:
        result = analyze_truncation(
            args.directory, args.output, args.condition, args.receiver
        )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
