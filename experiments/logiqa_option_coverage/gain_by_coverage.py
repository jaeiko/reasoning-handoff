"""17장: 초안이 네 보기를 다 검토했는지에 따라 나눈, 이어 쓰기와 즉시 답변의 정답률 차이."""
import collections

from common import CUTS, S4, check, ci95, finish, gain, gap, options_discussed, options_left, right, solo, unfinished

# (건수, 즉시 답변 정답, 이어 쓴 답 정답): 보기가 남음 / 다 검토함
TABLE = {
    ("online", 256): ((186, 126, 143), (12, 12, 11)),
    ("online", 512): ((67, 36, 44), (80, 64, 64)),
    ("online", 1024): ((28, 16, 23), (53, 34, 35)),
    ("offline", 0.25): ((167, 125, 135), (25, 16, 14)),
    ("offline", 0.5): ((205, 161, 178), (87, 57, 55)),
    ("offline", 0.75): ((57, 48, 51), (135, 102, 100)),
}


def split(ps):
    return [p for p in ps if options_left(p)], [p for p in ps if not options_left(p)]


def counts(ps):
    return len(ps), sum(right(p, "now") for p in ps), sum(right(p, "cont") for p in ps)


def differ_rate(ps):
    return round(100 * sum(p["now"]["answer"] != p["cont"]["answer"] for p in ps) / len(ps))


def main():
    print("## 17장 · 여섯 지점의 정답 수와 차이")
    ps = unfinished()
    at = lambda cut: [p for p in ps if (p["src"], p["cut"]) == cut]
    for cut in CUTS:
        left, done = split(at(cut))
        check(f"{cut[0]} {cut[1]}", (counts(left), counts(done)), TABLE[cut])
        print(f"         남음 {gain(left):+.1f}%p · 다 검토함 {gain(done):+.1f}%p")
    left, done = split(ps)
    check("합계 · 보기가 남음", counts(left), (710, 512, 574))
    check("합계 · 다 검토함", counts(done), (392, 285, 279))
    percent = lambda c: tuple(round(100 * x / c[0], 1) for x in c[1:])
    check("정답률(%) · 보기가 남음", percent(counts(left)), (72.1, 80.8))
    check("정답률(%) · 다 검토함", percent(counts(done)), (72.7, 71.2))
    check("남은 710건에서 이어 쓴 답만 / 즉시 답변만 정답",
          (sum(right(p, "cont") and not right(p, "now") for p in left), sum(right(p, "now") and not right(p, "cont") for p in left)), (94, 32))
    check("온라인 / 오프라인 초안", (sum(p["src"] == "online" for p in ps), sum(p["src"] == "offline" for p in ps)), (426, 676))

    print("\n## 17장 발표자 메모 · 두 집단의 격차가 유지되는가")
    check("전체 격차(%p)", (round(gap(ps), 1), ci95(ps, gap)), (10.3, (3.5, 18.0)))
    rest = [p for p in ps if (p["src"], p["cut"]) != ("online", 512)]
    a, b = split(rest)
    check("규칙을 정한 온라인 512를 뺀 차이(%p)", (round(gain(a), 1), round(gain(b), 1)), (8.4, -1.9))
    check("온라인 512를 뺀 격차(%p)", (round(gap(rest), 1), ci95(rest, gap, skip=14)), (10.3, (2.6, 19.1)))

    alone = solo("online_now", "online_solo_on")
    for name, key, expected in (
        ("수신 모델의 단독 풀이가 짧은 / 긴 쪽", lambda p: alone[p["item"], p["now"]["receiver"]]["out_tokens"], (4.6, 17.1)),
        ("초안이 짧은 / 긴 쪽", lambda p: p["now"]["draft_tokens"], (7.7, 17.0)),
    ):
        values = sorted(map(key, ps))
        middle = values[len(values) // 2]
        check(f"격차(%p) · {name}", (round(gap([p for p in ps if key(p) < middle]), 1), round(gap([p for p in ps if key(p) >= middle]), 1)), expected)

    groups = collections.defaultdict(list)
    for p in ps:
        groups[p["src"], p["item"], p["dir"]].append(p)
    both = [dict(item=k[1], gap=gap(g)) for k, g in groups.items() if gap(g) is not None]
    mean_gap = lambda gs: sum(g["gap"] for g in gs) / len(gs) if gs else None
    check("같은 문항·방향에서 두 상태가 모두 나온 쌍의 격차(%p)",
          (len(both), round(mean_gap(both), 1), ci95(both, mean_gap, skip=1)), (213, 6.1, (0.2, 12.4)))

    a, b = split([p for p in ps if p["src"] == "offline" and p["dir"] != f"{S4}->{S4}"])
    check("오프라인에서 4B의 자기 초안을 뺀 차이(%p)", (round(gain(a), 1), round(gain(b), 1)), (7.3, -0.9))
    for cut, expected in ((("online", 512), (40, 5)), (("offline", 0.5), (13, 26))):
        check(f"답이 달라진 비율(%) · {cut[0]} {cut[1]}", tuple(map(differ_rate, split(at(cut)))), expected)

    print("\n문서에는 없는 추가 점검")
    items = sorted({p["item"] for p in ps})
    without = [gap([p for p in ps if p["item"] != q]) for q in items]
    print(f"  문항을 하나씩 뺐을 때의 격차: {min(without):.1f}–{max(without):.1f}%p")
    stored = lambda qs: 100 * sum(p["cont"]["stored_correct"] - p["now"]["stored_correct"] for p in qs) / len(qs)
    print(f"  실행 당시 저장된 채점값을 쓴 격차: {stored(left) - stored(done):.1f}%p")
    narrow = sum((len(options_discussed(p["now"]["draft"], p["now"]["question"], sentences=False)) == 4) == options_left(p) for p in ps)
    print(f"  좁은 규칙과 넓은 규칙의 판정이 다른 초안: {len(ps)}건 중 {narrow}건")


if __name__ == "__main__":
    main()
    finish()
