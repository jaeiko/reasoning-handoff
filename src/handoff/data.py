from __future__ import annotations

import json
import random
import urllib.request
from pathlib import Path

from .core import atomic_json, digest, validate_text


BBH_REVISION = "9ee07bd481feebf959a6b59d61ea57bdcf30964d"
LOGIQA_REVISION = "955e1d3df6c59d9bfb44d9913da1e1a27ec14e18"
BBH_TASKS = (
    "logical_deduction_five_objects",
    "tracking_shuffled_objects_five_objects",
    "web_of_lies",
    "boolean_expressions",
    "date_understanding",
)
HF_DATA = {
    "aime2024": (
        "HuggingFaceH4/aime_2024",
        "2fe88a2f1091d5048c0f36abc874fb997b3dd99a",
        None,
        "train",
    ),
    "aime2025": ("math-ai/aime25", "563bb8404243c5f09de6ec262f2db674fe5bce9b", None, "test"),
    "aime2026": ("math-ai/aime26", "79037aebdb6580008fb960d17cb21fd3099083e3", None, "test"),
    "olympiad": (
        "Hothan/OlympiadBench",
        "91184b52131e7fc9455fef848035173aea8cc01a",
        "OE_TO_maths_en_COMP",
        "train",
    ),
    "arc": ("allenai/ai2_arc", "210d026faf9955653af8916fad021475a3f00453", "ARC-Challenge", "test"),
    "gsm8k": ("openai/gsm8k", "740312add88f781978c0658806c59bc2815b9866", "main", "test"),
    # revision은 최초 다운로드 후 고정할 것 (현재 None → 최신 커밋 사용)
    "mmlu_pro": ("TIGER-Lab/MMLU-Pro", None, None, "test"),
}


def download(url):
    with urllib.request.urlopen(url, timeout=60) as response:
        return response.read().decode("utf-8")


def load_items(path):
    rows = [
        json.loads(line)
        for line in Path(path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    ids = set()
    for row in rows:
        if not all(k in row for k in ("id", "dataset", "question", "answer", "kind")):
            raise ValueError("각 문항에는 id, dataset, question, answer, kind가 필요합니다")
        if row["id"] in ids:
            raise ValueError(f"중복 문항 ID: {row['id']}")
        ids.add(row["id"])
        validate_text(row["question"])
        if row["kind"] not in ("integer", "number", "choice", "exact", "olympiad"):
            raise ValueError("지원하지 않는 정답 형식")
    if not rows:
        raise ValueError("문항 파일이 비었습니다")
    return rows


def prepare(name, output, limit, seed, partition, task=None):
    """원문·해설을 프롬프트에 섞지 않고 고정 문항 집합을 만든다."""
    if limit <= 0:
        raise ValueError("limit은 양수여야 합니다")
    source = {}
    rows = []
    if name == "bbh":
        if task not in BBH_TASKS:
            raise ValueError(f"BBH task 후보: {BBH_TASKS}")
        url = f"https://raw.githubusercontent.com/suzgunmirac/BIG-Bench-Hard/{BBH_REVISION}/bbh/{task}.json"
        data = json.loads(download(url))["examples"]
        for i, d in enumerate(data):
            kind = "choice" if str(d["target"]).startswith("(") else "exact"
            rows.append(
                {
                    "id": f"bbh/{task}/{i}",
                    "dataset": f"bbh/{task}",
                    "question": d["input"],
                    "answer": d["target"],
                    "kind": kind,
                }
            )
        source = {"url": url, "revision": BBH_REVISION, "split": "official_unsplit"}
    elif name == "logiqa":
        split = "dev" if partition == "pilot" else "test"
        url = f"https://raw.githubusercontent.com/csitfun/LogiQA2.0/{LOGIQA_REVISION}/logiqa/DATA/LOGIQA/{split}.txt"
        for i, line in enumerate(download(url).splitlines()):
            d = json.loads(line)
            question = (
                d["text"]
                + "\n\n"
                + d["question"]
                + "\n"
                + "\n".join(f"({chr(65 + k)}) {option}" for k, option in enumerate(d["options"]))
            )
            rows.append(
                {
                    "id": f"logiqa/{split}/{d.get('id', i)}",
                    "dataset": "logiqa2",
                    "question": question,
                    "answer": chr(65 + d["answer"]),
                    "kind": "choice",
                }
            )
        source = {"url": url, "revision": LOGIQA_REVISION, "split": split}
    else:
        from datasets import load_dataset

        repo, revision, subset, split = HF_DATA[name]
        if name in ("aime2026", "olympiad") and partition == "pilot":
            raise ValueError(
                "설계상 최종 평가용 자료입니다. 파일럿에는 AIME 2024/2025 또는 일반 추론 개발 분할을 사용하세요"
            )
        if name in ("aime2024", "aime2025") and partition != "pilot":
            raise ValueError("AIME 2024/2025는 이 설계에서 개발 전용입니다")
        if name in ("arc", "gsm8k", "mmlu_pro") and partition == "pilot":
            split = "validation" if name in ("arc", "mmlu_pro") else "train"
        data = load_dataset(repo, subset, split=split, revision=revision)
        for i, d in enumerate(data):
            question = d.get("question", d.get("problem"))
            extra = {}
            if name.startswith("aime"):
                answer, kind = str(d["answer"]), "integer"
            elif name == "arc":
                # 숫자 선택지 라벨(1~4)도 원본 그대로 유지한다.
                question += "\n" + "\n".join(
                    f"({k}) {v}" for k, v in zip(d["choices"]["label"], d["choices"]["text"])
                )
                answer, kind = d["answerKey"], "choice"
            elif name == "gsm8k":
                answer, kind = d["answer"].split("####")[-1].strip(), "number"
            elif name == "mmlu_pro":
                question += "\n" + "\n".join(
                    f"({chr(65 + j)}) {opt}" for j, opt in enumerate(d["options"])
                )
                answer, kind = d["answer"], "choice"
            else:
                answer, kind = d["final_answer"], "olympiad"
                extra = {
                    k: d.get(k)
                    for k in ("answer_type", "is_multiple_answer", "unit", "error", "question_type")
                }
                if d.get("context"):
                    question = d["context"] + "\n\n" + question
            rows.append(
                {
                    "id": f"{name}/{split}/{d.get('question_id', d.get('id', i))}",
                    "dataset": name,
                    "question": question,
                    "answer": answer,
                    "kind": kind,
                    **extra,
                }
            )
        source = {"repo": repo, "revision": revision, "subset": subset, "split": split}
    original_count = len(rows)
    random.Random(seed).shuffle(rows)
    if name == "bbh":
        # 분할은 limit에 의존하지 않아 개발·평가 문항이 겹치지 않는다.
        rows = rows[:50] if partition == "pilot" else rows[50:]
    if limit > len(rows):
        raise ValueError(f"요청 {limit}개 > 분할의 가용 문항 {len(rows)}개")
    rows = rows[:limit]
    path = Path(output)
    if path.exists():
        raise FileExistsError(f"기존 문항 파일을 덮어쓰지 않습니다: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8"
    )
    load_items(path)
    atomic_json(
        str(path) + ".meta.json",
        {
            "source": source,
            "original_count": original_count,
            "partition": partition,
            "selection_seed": seed,
            "count": len(rows),
            "ids": [r["id"] for r in rows],
            "content_sha256": digest(rows),
        },
    )
    return {"path": str(path), "count": len(rows), "source": source}
