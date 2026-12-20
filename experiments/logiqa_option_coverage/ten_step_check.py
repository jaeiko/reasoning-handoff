"""논문에 남기는 LogiQA 10단계 숫자를 원기록에서 다시 센다.  python ten_step_check.py

짝: 문항 × 방향 × 단계마다 같은 초안을 받은 즉시 답변(handoff)과 이어 쓰기(handoff_fg).
'b/c'는 이어 쓰기만 맞은 수 / 즉시 답변만 맞은 수.
"""
import collections, json, re, sys
from math import comb
from common import REPO, RUNS_ROOT, check, finish

sys.path.insert(0, str(REPO / "scripts"))
from build_trace_marking import build_units, detect_mode, load, result

RUN = RUNS_ROOT / "ten_step_qwen3_4b_8b_logiqa100_prime"
MARKS = RUNS_ROOT
S4, S8 = "qwen3_4b", "qwen3_8b"


def mcnemar(b, c):
    n = b + c
    return min(1, 2 * sum(comb(n, k) for k in range(min(b, c) + 1)) / 2**n) if n else 1


def answer(r):
    """출력 원문에 적힌 마지막 <answer>. 추론 블록을 닫지 않아 채점되지 않은 답도 읽는다."""
    return (re.findall(r"<answer>\s*([A-D])\s*</answer>", r["generation"]["raw_text"] or "") or [None])[-1]


stored = lambda r: bool(r["evaluation"]["correct"])
by_text = lambda r: answer(r) == r["gold"]

rows = [json.loads(f.read_text(encoding="utf-8")) for f in (RUN / "records").glob("*.json")]
recovered = {(r["receiver"], r["item_id"]) for r in rows if r["condition"] == "solo_steps"
             and "recovered_cuts" in json.dumps({k: v for k, v in r.items() if k not in ("generation", "trace", "prompt")})}
pairs = collections.defaultdict(dict)
for r in rows:
    if r["condition"] in ("handoff", "handoff_fg") and r["status"] == "completed":
        pairs[r["provider"], r["step"], r["item_id"]]["more" if r["condition"].endswith("_fg") else "now"] = r


def counts(provider, steps, judge, skip=()):
    b = c = 0
    for (p, step, item), v in pairs.items():
        if p == provider and step in steps and (p, item) not in skip:
            x, y = judge(v["now"]), judge(v["more"])
            b, c = b + (y and not x), c + (x and not y)
    return b, c


def question_level(provider, judge, skip=()):
    """열 단계를 더해 이어 쓰기가 더 맞은 문항 수, 덜 맞은 문항 수."""
    net = collections.Counter()
    for (p, _, item), v in pairs.items():
        if p == provider and (p, item) not in skip:
            net[item] += judge(v["more"]) - judge(v["now"])
    return sum(x > 0 for x in net.values()), sum(x < 0 for x in net.values())


print("\n[10단계] 짝과 초안")
check("같은 초안을 받은 짝", (len(pairs), sum(v["now"]["prefix"]["text"] == v["more"]["prefix"]["text"] for v in pairs.values())), (1613, 1613))
solutions = {(p, i) for p, _, i in pairs}
check("단계가 있는 풀이 / 그중 단계 경계를 복원한 풀이", (len(solutions), len(solutions & recovered)), (162, 62))

print("\n[V-E] 즉시 답변과 이어 쓰기")
check("4B → 8B · 문항 단위", question_level(S4, stored), (12, 12))
check("8B → 4B · S8, S9", (counts(S8, {8}, stored), counts(S8, {9}, stored)), ((0, 6), (0, 9)))
check("8B → 4B · S8, S9의 p", (round(mcnemar(0, 6), 3), round(mcnemar(0, 9), 3)), (0.031, 0.004))
lost = [v["more"] for (p, s, _), v in pairs.items() if p == S8 and s < 10 and stored(v["now"]) and not stored(v["more"])]
check("8B → 4B · S1–9에서 즉시 답변만 맞음 / 그중 형식 오류", (len(lost), sum(r["evaluation"].get("answer") is None for r in lost)), (64, 28))
check("8B → 4B · S8, S9를 원문으로 채점", (counts(S8, {8}, by_text), counts(S8, {9}, by_text), round(mcnemar(0, 3), 2)), ((0, 3), (0, 3), 0.25))
check("8B → 4B · 문항 단위, 원문으로 채점", question_level(S8, by_text), (15, 13))

print("\n[V-E] 단계 경계를 복원한 62개를 뺐을 때 (문항 단위)")
for name, p in (("4B → 8B", S4), ("8B → 4B", S8)):
    for how, judge in (("저장된 채점", stored), ("원문 채점", by_text)):
        b, c = question_level(p, judge, recovered)
        print(f"  {name} · {how}: {b} 대 {c}, p = {mcnemar(b, c):.2f}")
print("  8B → 4B · S8, S9 원문 채점:", counts(S8, {8}, by_text, recovered), counts(S8, {9}, by_text, recovered))

print("\n[VI-B] 판정자가 붙인 결론 (명시 + 암시)")
raw, items, _ = load(str(RUN))
solo = {(r["condition"], r["item_id"], r["receiver"]): result(r) for r in raw if r["condition"] in ("solo_on", "solo_off")}
read = lambda name: {x["id"]: x["marks"] for x in map(json.loads, filter(str.strip, open(MARKS / name, encoding="utf-8")))}
marks = read("trace_marks_claude_tenstep_logiqa100.jsonl")
share, group = collections.defaultdict(lambda: [0, 0]), collections.defaultdict(lambda: [0] * 5)
for u in build_units(raw, items, detect_mode(raw), solo):
    _, item, provider = u["id"].split("|")
    for cut in u["cuts"]:
        end = sum(1 for _, b in u["lines"] if b <= cut["end"])
        seen = [m["option"] for m in marks[u["id"]] if m["line"] <= end and m["label"] in ("Implicit", "Explicit")]
        share[cut["key"]][0] += 1
        share[cut["key"]][1] += bool(seen)
        if seen:
            v, g = pairs[provider, cut["key"], item], group[seen[-1] == u["gold"]]
            for i, x in enumerate((1, stored(v["now"]), stored(v["more"]), answer(v["now"]) == seen[-1], answer(v["more"]) == seen[-1])):
                g[i] += x
print("  단계별 결론 포함 비율:", {s: round(100 * b / a, 1) for s, (a, b) in sorted(share.items())})
check("맞는 결론 · 건수, 즉시 정답, 이어 쓰기 정답", tuple(group[True][:3]), (457, 450, 444))
check("틀린 결론 · 건수, 즉시 정답, 이어 쓰기 정답", tuple(group[False][:3]), (103, 3, 1))
for name, i in (("즉시 답변", 3), ("이어 쓰기", 4)):
    print(f"  {name} · 결론을 따른 비율: 맞는 결론 {100 * group[True][i] / group[True][0]:.1f}%, 틀린 결론 {100 * group[False][i] / group[False][0]:.1f}%")
both = sum(group[k][i] for k in group for i in (3, 4)) / sum(2 * group[k][0] for k in group)
check("두 방식을 합쳐 결론을 따른 비율(%)", round(100 * both), 98)
check("판정자가 라벨을 붙인 풀이", len(marks), 162)
finish()
