"""16장: 온라인 512토큰에서 수신 모델이 더 썼는가, 초안에 없던 보기를 검토했는가."""
from statistics import median

from common import TO_4B, TO_8B, check, finish, options_discussed, pairs, right

# 좁은 규칙으로 센 뒤 보기별 첫 언급을 모두 읽고 손으로 고친 세 건
DRAFT_COVERS_ALL = {("11606", TO_8B), ("1960", TO_4B)}
RECEIVER_ADDS = {("3973", TO_8B): {"D"}}


def main():
    print("## 16장 · 온라인 512토큰")
    at512 = [p for p in pairs() if p["src"] == "online" and p["cut"] == 512]
    valid = [p for p in at512 if p["valid"]]
    stopped, closed = [p for p in valid if not p["closed"]], [p for p in valid if p["closed"]]
    wrote = lambda ps: (sum(p["cont"]["added_tokens"] > 0 for p in ps), len(ps))
    check("계획 / 유효", (len(at512), len(valid)), (200, 199))
    for name, d, a, b in (("4B → 8B", TO_8B, (72, 72), (0, 28)), ("8B → 4B", TO_4B, (75, 75), (0, 24))):
        check(f"{name} 상한 도달 초안에서 더 씀", wrote([p for p in stopped if p["dir"] == d]), a)
        check(f"{name} 풀이를 끝낸 초안에서 더 씀", wrote([p for p in closed if p["dir"] == d]), b)
    check("더 쓴 길이의 중앙값(토큰)", median(p["cont"]["added_tokens"] for p in stopped), 347)

    left, new, unchanged, rule_differs = [], [], [], 0
    for p in stopped:
        k = (p["item"], p["dir"])
        seen = set("ABCD") if k in DRAFT_COVERS_ALL else options_discussed(p["now"]["draft"], p["now"]["question"], sentences=False)
        rule_differs += (len(seen) == 4) != (len(p["seen"]) == 4)
        if len(seen) == 4:
            continue
        left.append(p)
        added = options_discussed(p["cont"]["added_text"], p["now"]["question"], sentences=False) | RECEIVER_ADDS.get(k, set())
        (new if added - seen else unchanged).append(p)
    by_dir = lambda ps: tuple(sum(p["dir"] == d for p in ps) for d in (TO_8B, TO_4B))
    check("네 보기를 다 검토하지 못한 초안(4B→8B, 8B→4B)", by_dir(left), (33, 34))
    check("새 보기를 검토한 경우(4B→8B, 8B→4B)", by_dir(new), (32, 32))
    check("새 보기가 없는 문항", sorted(int(p["item"]) for p in unchanged), [6805, 12417, 14861])
    check("67건이 나온 서로 다른 문항 수", len({p["item"] for p in left}), 39)
    check("17장의 자동 규칙과 수기 판정이 다른 초안", rule_differs, 0)

    print("\n## 17장 질의응답 · 두 답이 달랐던 경우")
    differ = [p for p in stopped if p["now"]["answer"] != p["cont"]["answer"]]
    only_cont = sum(right(p, "cont") for p in differ)
    only_now = sum(right(p, "now") for p in differ)
    check("다름 / 이어 쓴 답만 정답 / 즉시 답변만 정답 / 둘 다 오답",
          (len(differ), only_cont, only_now, len(differ) - only_cont - only_now), (31, 17, 9, 5))


if __name__ == "__main__":
    main()
    finish()
