"""19장: 완성된 초안(오프라인 100%)이 틀렸을 때 수신 모델이 고치는가."""
from common import S4, S8, S17, check, finish, load, pairs, solo


def correct(r):
    return r["answer"] == r["gold"]


def table_row(drafts, alone, provider, receiver):
    """(완성된 초안, 초안이 틀림, 그중 수신 모델 단독으로 정답, 초안을 받고 정답)"""
    wrong = [r for r in drafts if not correct(alone[r["item"], provider])]
    return len(drafts), len(wrong), sum(correct(alone[r["item"], receiver]) for r in wrong), sum(map(correct, wrong))


def main():
    print("## 19장 · 완성된 초안")
    alone = solo("offline_1", "solo_on")
    full = {}
    for run in ("offline_1", "offline_2"):
        for r in load(run):
            if r["cond"] == "handoff_fg" and r["cut"] == 1.0 and r["status"] == "completed":
                full.setdefault((r["item"], r["dir"]), r)
    full = list(full.values())
    for name, a, b, expected in (("4B → 8B", S4, S8, (100, 21, 5, 0)), ("8B → 4B", S8, S4, (99, 20, 4, 0))):
        check(f"{name} · 추가 추론 허용", table_row([r for r in full if r["provider"] == a], alone, a, b), expected)
    check("추론을 더 쓰지 않음 / 초안과 같은 답",
          (sum(r["added_tokens"] == 0 for r in full), sum(r["answer"] == alone[r["item"], r["provider"]]["answer"] for r in full)), (199, 199))
    paired = [p for p in pairs() if p["src"] == "offline" and p["cut"] == 1.0]
    check("즉시 답변까지 있는 초안 / 두 방식 모두 초안과 같은 답",
          (len(paired), sum(p["now"]["answer"] == p["cont"]["answer"] == alone[p["item"], p["now"]["provider"]]["answer"] for p in paired)), (191, 191))

    local_alone = solo("local_offline", "solo_on")
    local = lambda provider, cut: [r for r in load("local_offline") if r["cond"] == "handoff" and r["provider"] == provider and r["cut"] == cut]
    for name, a, b, expected in (("1.7B → 4B", S17, S4, (100, 35, 18, 2)), ("4B → 1.7B", S4, S17, (100, 22, 5, 1))):
        check(f"{name} · 로컬 즉시 답변", table_row(local(a, 1.0), local_alone, a, b), expected)
    check("1.7B → 4B · 같은 초안을 75%에서 자르면 정답", table_row(local(S17, 0.75), local_alone, S17, S4)[3], 15)

    solos = [*alone.values(), *local_alone.values()]
    check("단독 실행에서 다시 읽은 답과 저장된 채점값이 다른 기록", sum(correct(r) != r["stored_correct"] for r in solos), 0)


if __name__ == "__main__":
    main()
    finish()
