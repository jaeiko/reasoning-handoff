# 2026년 11월 29일 학교 GPU 배포본

학교 GPU의 AIME 온라인 재실험과 후속 예약에 적용한 코드입니다. 배포 당시 각 파일의 SHA-256은 `release-files.json`에 있습니다. 학교 서버로 보낸 압축 파일의 SHA-256은 `5d0b7c63a18154ea972d0b189a3b04b8ba958686f2b91ef0fd69d3fee339d612`입니다.

| 확인할 내용 | 파일 |
|---|---|
| 온라인 토큰 상한과 오프라인 비율에 따라 풀이를 자르고 수신 모델에 보내는 과정 | `study.py`의 `Study.source`, `Study.receive` |
| 수신 모델에 보낸 글에서 정답 숫자와 최종 답을 지목한 표현을 찾는 규칙 | `measurement/exposure.py`, `measurement/numeric_exposure.py` |
| 저장된 AIME 원문과 수신 프롬프트를 대조하는 과정 | `audit_aime.py` |
| 기존 기록을 이어 쓰는 방법과 학교 GPU의 실행 순서 | `upgrade.py`, `priority-1129/priority_queue.py` |

`upgrade.py`는 당시 학교 서버의 폴더, 기존 실험 계획, 저장된 체크포인트를 확인한 뒤 작동합니다. 새 환경에서 고정 구간 온라인·오프라인 실험을 준비하는 방법은 저장소의 실행 안내에 있습니다. [고정 구간 실험 실행 안내](../../docs/fixed-cut-continuation.md)
