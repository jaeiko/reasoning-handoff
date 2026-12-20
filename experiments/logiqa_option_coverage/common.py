"""LogiQA 보기 검토 집계의 공통 코드: 원기록 읽기, 보기 판정 규칙, 짝 만들기, 신뢰구간.

원기록은 읽기만 한다. 표준 라이브러리만 쓴다.
"""
import collections
import functools
import glob
import json
import os
import random
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
# 원기록은 저장소에 없다. 다른 곳에 있으면 환경변수로 알려 준다.
RUNS_ROOT = Path(os.environ.get("HANDOFF_RUNS", REPO / "runs"))
QUESTIONS = Path(os.environ.get("HANDOFF_LOGIQA", REPO / "data/pilot_logiqa_100.jsonl"))
RUNS = {
    "online_now": RUNS_ROOT / "vast_qwen3_4b_8b_logiqa100_fg_online",  # 즉시 답변 + 단독 실행
    "online_cont_a": RUNS_ROOT / "vast_qwen3_4b_8b_logiqa100_onlinefg_a",  # 4B → 8B 이어 쓰기
    "online_cont_b": RUNS_ROOT / "vast_qwen3_4b_8b_logiqa100_onlinefg_b",  # 8B → 4B 이어 쓰기
    "offline_1": RUNS_ROOT / "vast_qwen3_4b_8b_logiqa100_fg_r1_offline",
    "offline_2": RUNS_ROOT / "vast_qwen3_4b_8b_logiqa100_fg_r2_offline",
    "local_offline": RUNS_ROOT / "qwen3_1_7b_4b_local_logiqa100_offline",  # 1.7B ↔ 4B, 즉시 답변만
}

S4, S8, S17 = "qwen3_4b", "qwen3_8b", "qwen3_1_7b"
TO_8B, TO_4B = f"{S4}->{S8}", f"{S8}->{S4}"
CUTS = [("online", 256), ("online", 512), ("online", 1024), ("offline", 0.25), ("offline", 0.5), ("offline", 0.75)]


# ---------------------------------------------------------------- 원기록 읽기

def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


@functools.lru_cache(None)
def questions():
    return {q["id"]: q for q in read_jsonl(QUESTIONS)}


def final_answer(text):
    """출력에서 마지막 <answer>X</answer>의 선택지를 읽는다."""
    found = re.findall(r"<answer>\s*([A-D])\s*</answer>", text or "")
    return found[-1] if found else None


def _slim(path):
    with open(path, encoding="utf-8") as f:
        r = json.load(f)
    gen, prefix = r.get("generation") or {}, r.get("prefix") or {}
    donor, cont = r.get("donor_generation") or {}, r.get("continuation") or {}
    q = questions()[r["item_id"]]
    ratio = r.get("ratio")
    return dict(
        item=r["item_id"].split("/")[-1], question=q["question"], gold=r.get("gold") or q["answer"],
        cond=r["condition"], dir=r.get("direction"), provider=r.get("provider"), receiver=r.get("receiver"),
        cut=r["budget"] if r.get("budget") is not None else ratio if ratio is not None else prefix.get("requested_ratio"),
        status=r.get("status"), answer=final_answer(gen.get("raw_text")),
        stored_correct=bool((r.get("evaluation") or {}).get("correct")),
        draft=prefix.get("text"), draft_tokens=prefix.get("tokens"), draft_status=r.get("donor_trace_status"),
        donor_ids=donor.get("ids"), donor_tokens=donor.get("output_tokens") or 0,
        out_tokens=gen.get("output_tokens") or 0,
        added_text=cont.get("text") or "", added_tokens=cont.get("tokens") or 0,
    )


@functools.lru_cache(None)
def load(run):
    files = sorted(glob.glob(str(RUNS[run] / "records" / "*.json")))
    if not files:
        raise FileNotFoundError(f"원기록이 없습니다: {RUNS[run]}")
    with ThreadPoolExecutor(8) as pool:
        return list(pool.map(_slim, files))


def solo(run, cond):
    """단독 실행 기록을 (문항, 모델)로 찾는다."""
    return {(r["item"], r["receiver"]): r for r in load(run) if r["cond"] == cond}


# ---------------------------------------------------------------- 보기 판정 규칙

# 줄 첫머리의 보기 기호: "C) ...", "Option C: ..."
LINE_LABEL = re.compile(r"^[ \t*\-]*(?:[Oo]ption )?\(?([A-D])(?:\)|\.(?= )|:)", re.M)
# 문장 속 "Option C". "Option A, B"처럼 나열한 경우는 뺀다.
IN_TEXT = re.compile(r"\b[Oo]ption \(?([A-D])\b\)?(?!\s*(?:,|/|-|–|to|and|or)\s*\(?(?:[Oo]ption )?[A-D]\b)")
# 기호로 시작하는 문장: "C is about ...", "So D says ..."
_VERB = (r"(?:is about|says|states|suggests|claims|talks|mentions|implies|argues|describes|refers|points|proposes|asserts"
         r"|involves|seems|would be|might be|could be|isn't|doesn't|is not|is the|is a|is too|is incorrect|is correct|is wrong)")
SENTENCE = re.compile(r"(?:^|[.!?:]\s+|\n)(?:So |But |And |Then |Now |Next |Maybe |Also |Similarly,? |Wait,? )?([A-D]) " + _VERB)
_LIST_LINE = re.compile(r"^[ \t*\-]*(?:[Oo]ption )?\(?([A-D])(?:\)|\.|:)\s*(.*)$")


def _norm(s):
    return re.sub(r"\W+", " ", s.lower()).strip()


def _drop_restated_lists(text, question):
    """보기 원문을 세 줄 이상 잇달아 옮겨 적기만 한 목록을 지운다."""
    options = {a: _norm(b) for a, b in re.findall(r"^\(([A-D])\) (.*)$", question, re.M)}
    lines, label = text.split("\n"), []
    for line in lines:
        m, pure = _LIST_LINE.match(line), False
        if m:
            a, b = _norm(m.group(2)), options.get(m.group(1), "~")
            pure = a == b or (len(a) > 15 and (a.startswith(b) or b.startswith(a)) and len(a) <= len(b) + 12)
        label.append(m.group(1) if pure else "" if not line.strip() else None)  # 보기 / 빈 줄 / 그 밖
    drop, i = set(), 0
    while i < len(lines):
        if not label[i]:
            i += 1
            continue
        j, run = i, []
        while j < len(lines) and label[j] is not None:
            if label[j]:
                run.append(j)
            j += 1
        if len(run) >= 3:
            drop.update(run)
        i = j
    return "\n".join(line for k, line in enumerate(lines) if k not in drop)


def options_discussed(text, question, sentences=True):
    """글에서 개별로 꺼낸 보기의 집합. sentences=False는 16장에서 쓴 좁은 규칙이다."""
    text = _drop_restated_lists(text or "", question)
    found = set(LINE_LABEL.findall(text)) | set(IN_TEXT.findall(text))
    return found | set(SENTENCE.findall(text)) if sentences else found


# ---------------------------------------------------------------- 같은 초안의 즉시 답변과 이어 쓴 답 짝짓기

@functools.lru_cache(None)
def pairs():
    """짝마다 now(즉시 답변), cont(이어 쓴 답), seen(초안이 검토한 보기)을 담는다.

    closed: 제공 모델이 풀이를 끝낸 초안. valid: 빈 초안 등으로 실패하지 않은 전달.
    """
    out = []

    def add(src, now, cont, closed, valid):
        out.append(dict(src=src, item=now["item"], dir=now["dir"], cut=now["cut"], gold=now["gold"], closed=closed, valid=valid,
                        seen=options_discussed(now["draft"], now["question"]), now=now, cont=cont))

    key = lambda r: (r["item"], r["dir"], r["cut"])
    cont = {key(r): r for run in ("online_cont_a", "online_cont_b") for r in load(run)}
    for r in load("online_now"):
        if r["cond"] == "online_handoff":
            c = cont[key(r)]
            assert r["draft"] == c["draft"] and r["donor_ids"] == c["donor_ids"], key(r)
            add("online", r, c, r["draft_status"] == "complete", r["status"] == "completed")

    cont = {}
    for run in ("offline_1", "offline_2"):
        for r in load(run):
            if r["cond"] in ("handoff_fg", "self_fg"):
                cont.setdefault(key(r), r)
    for r in load("offline_1"):
        c = cont.get(key(r))
        if r["cond"] in ("handoff", "self") and c and r["status"] == c["status"] == "completed":
            assert r["draft"] == c["draft"], key(r)
            add("offline", r, c, r["cut"] == 1.0, True)
    return out


def unfinished():
    """17장의 1,102쌍: 제공 모델이 풀이를 끝내지 않은 유효한 초안."""
    return [p for p in pairs() if p["valid"] and not p["closed"]]


def right(p, mode):
    return p[mode]["answer"] == p["gold"]


def options_left(p):
    return len(p["seen"]) < 4


def gain(ps):
    """이어 쓴 답의 정답률 − 즉시 답변의 정답률(%p)."""
    return 100 * sum(right(p, "cont") - right(p, "now") for p in ps) / len(ps) if ps else None


def gap(ps):
    """보기가 남은 초안의 gain − 다 검토한 초안의 gain(%p)."""
    left, done = [p for p in ps if options_left(p)], [p for p in ps if not options_left(p)]
    return gain(left) - gain(done) if left and done else None


# ---------------------------------------------------------------- 신뢰구간과 대조

REPEATS = 4000


def ci95(ps, stat, skip=0):
    """문항 100개를 단위로 다시 뽑은 95% 구간.

    skip은 앞서 쓴 구간의 개수다. 발표자료의 구간은 난수 하나를 이어 쓰며 계산했으므로,
    같은 수만큼 난수를 건너뛰어야 같은 값이 나온다. 순서를 바꾸면 끝값이 최대 0.4쯤 달라진다.
    """
    items = sorted({p["item"] for p in pairs()})
    rng = random.Random(17)
    for _ in range(skip * REPEATS * len(items)):
        rng.random()
    by_item = collections.defaultdict(list)
    for p in ps:
        by_item[p["item"]].append(p)
    values = []
    for _ in range(REPEATS):
        v = stat([p for q in rng.choices(items, k=len(items)) for p in by_item.get(q, ())])
        if v is not None:
            values.append(v)
    values.sort()
    return round(values[int(0.025 * len(values))], 1), round(values[int(0.975 * len(values))], 1)


CHECKS = []


def check(label, value, in_doc):
    """계산한 값이 발표자료 수정안에 적힌 값과 같은지 표시한다."""
    same = value == in_doc
    CHECKS.append(same)
    print(f"  [{'일치' if same else '다름'}] {label}: {value}" + ("" if same else f"  ← 문서에는 {in_doc}"))


def finish():
    bad = CHECKS.count(False)
    print(f"\n문서와 대조한 {len(CHECKS)}개 중 {len(CHECKS) - bad}개 일치" + (f", {bad}개 다름" if bad else ""))
    sys.exit(1 if bad else 0)
