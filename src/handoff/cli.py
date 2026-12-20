import argparse
import dataclasses
import json

from .audit import audit_run
from .core import MODELS, atomic_json
from .data import HF_DATA, prepare
from .preflight import DEPENDENCY_PROFILES, preflight
from .judgment import conditional_accuracy, export_candidates
from .report import export_review, summarize
from .readiness import check_solo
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
    check.add_argument("--verify-residency", action="store_true", help="두 모델 적재·짧은 워밍업")
    check.add_argument("--allow-legacy-boundary", action="store_true",
                       help="구버전 sentence 재현 전용; 부분 풀이 토큰 상한을 보장하지 않음")
    check.add_argument("--output", default="runs/environment/preflight.json")
    check.add_argument("--dependency-profile", choices=DEPENDENCY_PROFILES, default="gpu",
                       help="gpu: CUDA 13 (torch 2.14.1), gpu-cu128: CUDA 12.8 (torch 2.11.0); "
                            "scripts/detect_gpu_profile.sh 으로 자동 감지 가능")
    data = sub.add_parser("prepare", help="자료 다운로드 및 문항 ID 고정")
    data.add_argument("--dataset", choices=["logiqa", *HF_DATA], required=True)
    data.add_argument("--partition", choices=["pilot", "evaluation"], required=True)
    data.add_argument("--limit", type=int, default=10)
    data.add_argument("--seed", type=int, default=20261022)
    data.add_argument("--output", required=True)
    execution = sub.add_parser("run", help="단독·전달·온라인 실행")
    execution.add_argument("--config", required=True)
    execution.add_argument("--data", required=True)
    execution.add_argument("--output", required=True)
    execution.add_argument("--backend", choices=["mock", "transformers"], default="transformers")
    execution.add_argument("--stage", choices=["all", "solo", "handoff", "handoff_fg", "online", "online_fg"],
                           default="all", help="handoff_fg: 같은 prefix로 thinking을 이어 쓰는 수신 free generation; "
                           "online_fg: 온라인 budget prefix를 수신이 이어 쓰는 free generation")
    execution.add_argument("--model", choices=MODELS)
    execution.add_argument("--provider", choices=MODELS)
    execution.add_argument("--receiver", choices=MODELS)
    execution.add_argument("--both-directions", action="store_true",
                           help="설정의 두 모델을 함께 적재하고 양방향을 같은 프로세스에서 실행")
    execution.add_argument("--allow-legacy-boundary", action="store_true",
                           help="구버전 sentence 재현 전용; 새 실험에서는 사용하지 않음")
    report = sub.add_parser("summarize", help="문제 단위 대응 비교")
    report.add_argument("directory")
    report.add_argument("--allow-synthetic", action="store_true")
    audit = sub.add_parser("audit", help="전달 prefix·생성 원문·채점·누락 기록 검수")
    audit.add_argument("directory")
    audit.add_argument("--data", help="문항 스냅샷이 없는 구버전 실행의 원본 JSONL")
    audit.add_argument("--output", help="기본: 실행 폴더의 audit.json")
    audit.add_argument("--allow-incomplete", action="store_true", help="진행 중 누락은 허용하되 기록 오류는 실패")
    review = sub.add_parser("export-review", help="수동 검토표 내보내기")
    review.add_argument("directory")
    candidates = sub.add_parser("export-candidates",
                                help="오프라인 노출 판정 후보 (v6 검출기 언급·선택 후보) 내보내기")
    candidates.add_argument("directory")
    candidates.add_argument("--output", help="기본: 실행 폴더의 exposure_candidates.jsonl")
    conditional = sub.add_parser("conditional-accuracy",
                                 help="판정 파일로 조건 그룹별 P(정답 | 노출 아님) 계산")
    conditional.add_argument("directory")
    conditional.add_argument("--judgments", help="judgment가 채워진 후보 JSONL; 없으면 전부 미판정")
    conditional.add_argument("--output", help="기본: 실행 폴더의 conditional_accuracy.json")
    readiness = sub.add_parser("check-solo", help="단독 답 형식·소스 완결·cut 준비 상태 검사")
    readiness.add_argument("directory")
    readiness.add_argument("--output", help="기본: 실행 폴더의 solo_readiness.json")
    readiness.add_argument("--allow-legacy-boundary", action="store_true",
                           help="상한 위반을 보고하면서 구버전 재현 준비만 허용")
    rebuild = sub.add_parser("rebuild-solos", help="단독 원문·비용·실패를 보존해 새 전달문 만들기")
    rebuild.add_argument("--source", required=True)
    rebuild.add_argument("--source-code", required=True)
    rebuild.add_argument("--config", required=True)
    rebuild.add_argument("--output", required=True)
    rebuild.add_argument("--data", help="원본 실행에 inputs/items.jsonl이 없을 때 원본 문항 파일 (해시로 검증)")
    rebuild.add_argument("--accept-generation-change", metavar="REASON",
                         help="생성 코드가 바뀌었어도 재사용하는 검토 사유. solo_reuse.json에 기록된다")
    args = parser.parse_args(argv)
    if args.command == "doctor":
        result = doctor()
    elif args.command == "rebuild-solos":
        from .reuse import rebuild_solos

        result = rebuild_solos(args.source, args.output, args.config, args.source_code,
                               data_path=args.data,
                               accept_generation_change=args.accept_generation_change)
    elif args.command == "preflight":
        result = preflight(args.config, args.provider, args.receiver, args.dependency_profile,
                           verify_residency=args.verify_residency,
                           allow_legacy_boundary=args.allow_legacy_boundary)
        atomic_json(args.output, result)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        if not result["ready"]:
            raise SystemExit(2)
        return
    elif args.command == "models":
        result = [dataclasses.asdict(m) for m in MODELS.values()]
    elif args.command == "prepare":
        result = prepare(
            args.dataset, args.output, args.limit, args.seed, args.partition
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
            both_directions=args.both_directions,
            allow_legacy_boundary=args.allow_legacy_boundary,
        )
    elif args.command == "summarize":
        result = summarize(args.directory, args.allow_synthetic)
    elif args.command == "audit":
        result = audit_run(
            args.directory, data_path=args.data, output=args.output,
            require_complete=not args.allow_incomplete,
        )
        print(json.dumps(result, ensure_ascii=False, indent=2))
        if not result["ok"]:
            raise SystemExit(2)
        return
    elif args.command == "check-solo":
        result = check_solo(args.directory, args.output,
                            allow_legacy_boundary=args.allow_legacy_boundary)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        if not result["ready_for_handoff"]:
            raise SystemExit(2)
        return
    elif args.command == "export-candidates":
        result = export_candidates(args.directory, args.output)
    elif args.command == "conditional-accuracy":
        result = conditional_accuracy(args.directory, args.judgments, args.output)
    else:
        result = export_review(args.directory)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
