"""20장: 저장된 온라인 전달에 전환 규칙을 적용한다.

규칙: 제공 모델이 풀이를 끝냈거나 초안이 네 보기를 다 검토했으면 즉시 답변, 아니면 이어 쓴 답을 고른다.
이미 저장된 두 출력 중 하나를 고르는 모의 적용이며, 규칙을 실시간으로 실행한 결과가 아니다.
"""
from common import check, ci95, finish, options_left, pairs, right


def always_now(p):
    return "now"


def always_continue(p):
    return "cont"


def rule(p):
    return "cont" if options_left(p) and not p["closed"] else "now"


def tokens(ps, policy):
    """제공 모델과 수신 모델이 생성한 토큰의 합."""
    return sum(p[policy(p)]["donor_tokens"] + p[policy(p)]["out_tokens"] for p in ps)


def token_change(ps):
    return 100 * (tokens(ps, rule) / tokens(ps, always_continue) - 1)


def accuracy_change(ps):
    return 100 * sum(p["valid"] and right(p, rule(p)) - right(p, "cont") for p in ps) / len(ps)


def main():
    print("## 20장 · 전환 규칙의 모의 적용")
    planned = [p for p in pairs() if p["src"] == "online"]
    valid = [p for p in planned if p["valid"]]
    check("계획 / 유효", (len(planned), len(valid)), (600, 597))
    for name, policy, expected in (("항상 즉시 답변", always_now, (440, 501)), ("항상 이어 쓰기", always_continue, (472, 1370)), ("보기가 남았을 때만 이어 쓰기", rule, (472, 1240))):
        check(f"{name} · 정답, 평균 토큰", (sum(right(p, policy(p)) for p in valid), round(tokens(planned, policy) / len(planned))), expected)
    go = sum(rule(p) == "cont" for p in valid)
    check("이어 씀 / 즉시 답함 / 그중 풀이를 끝낸 초안", (go, len(valid) - go, sum(p["closed"] for p in valid)), (281, 316, 171))
    check("규칙만 정답 / 항상 이어 쓰기만 정답",
          (sum(right(p, rule(p)) and not right(p, "cont") for p in valid), sum(right(p, "cont") and not right(p, rule(p)) for p in valid)), (5, 5))
    check("토큰 변화(%)", (round(token_change(planned), 1), ci95(planned, token_change, skip=16)), (-9.5, (-13.1, -6.2)))
    check("정답률 변화(%p)", (round(accuracy_change(planned), 1), ci95(planned, accuracy_change, skip=15)), (0.0, (-1.2, 1.2)))
    received = lambda policy: sum(p[policy(p)]["out_tokens"] for p in valid)
    check("수신 모델의 토큰만 본 변화(%)", round(100 * (received(rule) / received(always_continue) - 1), 1), -14.9)


if __name__ == "__main__":
    main()
    finish()
