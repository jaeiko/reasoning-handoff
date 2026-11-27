from __future__ import annotations

import json
import random
import urllib.request
from pathlib import Path

from .core import atomic_json, digest, validate_text
from .aime25_inputs import repair_question, repaired_source_metadata


LOGIQA_REVISION = "955e1d3df6c59d9bfb44d9913da1e1a27ec14e18"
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
    "zebralogic": ("WildEval/ZebraLogic", "0a473f5a0054835754ed156d5a79c6ce27178bb1", "mc_mode", "test"),
    "mmlupro": ("TIGER-Lab/MMLU-Pro", "b189ec765aa7ed75c8acfea42df31fdae71f97be", None, "test"),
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
        try:
            validate_text(row["question"])
        except ValueError as exc:
            raise ValueError(f"문항 {row['id']}: {exc}") from exc
        if row["kind"] not in ("integer", "number", "choice", "exact", "olympiad"):
            raise ValueError("지원하지 않는 정답 형식")
    if not rows:
        raise ValueError("문항 파일이 비었습니다")
    return rows


def prepare(name, output, limit, seed, partition):
    """원문·해설을 프롬프트에 섞지 않고 고정 문항 집합을 만든다."""
    if limit <= 0:
        raise ValueError("limit은 양수여야 합니다")
    if partition not in ("pilot", "evaluation"):
        raise ValueError("partition은 pilot 또는 evaluation이어야 합니다")
    source = {}
    rows = []
    question_repairs = []
    if name == "logiqa":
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
        # The official files reuse a few source ids for different questions
        # (dev: 10973, 10882). Only those rows get the source line number appended;
        # every other id is unchanged.
        seen = {}
        for row in rows:
            seen[row["id"]] = seen.get(row["id"], 0) + 1
        for i, row in enumerate(rows):
            if seen[row["id"]] > 1:
                row["id"] = f"{row['id']}@{i}"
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
        if name in ("arc", "gsm8k", "mmlupro") and partition == "pilot":
            split = "validation" if name in ("arc", "mmlupro") else "train"
        data = load_dataset(repo, subset, split=split, revision=revision)
        for i, d in enumerate(data):
            question = d.get("question", d.get("problem"))
            extra = {}
            if name.startswith("aime"):
                answer, kind = str(d["answer"]), "integer"
                if name == "aime2025":
                    question, repair = repair_question(question, d.get("id", i), revision=revision)
                    if repair:
                        question_repairs.append(repair)
            elif name == "arc":
                # 숫자 선택지 라벨(1~4)도 원본 그대로 유지한다.
                question += "\n" + "\n".join(
                    f"({k}) {v}" for k, v in zip(d["choices"]["label"], d["choices"]["text"])
                )
                answer, kind = d["answerKey"], "choice"
            elif name == "gsm8k":
                answer, kind = d["answer"].split("####")[-1].strip(), "number"
            elif name == "zebralogic":
                # mc_mode: puzzle(지문) + question + choices
                choices = d["choices"]
                matching = [k for k, choice in enumerate(choices) if choice == d["answer"]]
                if len(matching) != 1:
                    raise ValueError(
                        f"ZebraLogic 문항 {d.get('id', i)}의 정답과 일치하는 보기는 1개여야 합니다"
                    )
                question = (
                    d["puzzle"]
                    + "\n\n"
                    + d["question"]
                    + "\n"
                    + "\n".join(f"({chr(65 + k)}) {opt}" for k, opt in enumerate(choices))
                )
                answer, kind = chr(65 + matching[0]), "choice"
                # All questions about the same puzzle stay in one partition.
                # Assignment is independent of the selection seed and limit.
                extra = {"puzzle_group_id": digest(" ".join(d["puzzle"].split()))}
            elif name == "mmlupro":
                # Match the benchmark's real options and preserve the gold option's text.
                options = {
                    chr(65 + k): opt for k, opt in enumerate(d["options"]) if opt != "N/A"
                }
                original_answer = d["answer"]
                if original_answer not in options:
                    raise ValueError(
                        f"MMLU-Pro 문항 {d.get('question_id', i)}의 정답이 실제 보기에 없습니다"
                    )
                answer = chr(65 + list(options).index(original_answer))
                question += "\n" + "\n".join(
                    f"({chr(65 + k)}) {opt}" for k, opt in enumerate(options.values())
                )
                kind = "choice"
                extra = {"category": d.get("category")}
            else:
                answer, kind = d["final_answer"], "olympiad"
                extra = {
                    k: d.get(k)
                    for k in ("answer_type", "is_multiple_answer", "unit", "error", "question_type")
                }
                if d.get("context"):
                    question = d["context"] + "\n\n" + question
            item_id = d.get("question_id", d.get("id", i)) if name == "mmlupro" else d.get("id", i)
            rows.append(
                {
                    "id": f"{name}/{split}/{item_id}",
                    "dataset": name,
                    "question": question,
                    "answer": answer,
                    "kind": kind,
                    **extra,
                }
            )
        source = {"repo": repo, "revision": revision, "subset": subset, "split": split}
        if name == "mmlupro":
            source["option_preprocessing"] = "remove_na_and_remap_answer_v1"
    original_count = len(rows)
    if name == "zebralogic":
        rows = [
            row for row in rows
            if (int(row["puzzle_group_id"], 16) % 5 == 0) == (partition == "pilot")
        ]
        source["answer_preprocessing"] = "choice_text_to_label_v1"
        source["partitioning"] = {
            "version": "puzzle_sha256_mod5_v1",
            "group_key": "sha256_of_whitespace_normalized_puzzle",
            "pilot_buckets": [0],
            "evaluation_buckets": [1, 2, 3, 4],
            "selection_seed_independent": True,
        }
    eligible_count = len(rows)
    random.Random(seed).shuffle(rows)
    if limit > len(rows):
        raise ValueError(f"요청 {limit}개 > 분할의 가용 문항 {len(rows)}개")
    rows = rows[:limit]
    if name == "aime2025":
        selected_ids = {r["id"] for r in rows}
        source = repaired_source_metadata(source, [r for r in question_repairs
                                                   if r["item_id"] in selected_ids])
    # Validate before creating output; malformed source text must not leave an
    # apparently prepared input file for a later GPU run to consume.
    for row in rows:
        try:
            validate_text(row["question"])
        except ValueError as exc:
            raise ValueError(f"문항 {row['id']}: {exc}") from exc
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
            "eligible_count": eligible_count,
            "partition": partition,
            "selection_seed": seed,
            "count": len(rows),
            "ids": [r["id"] for r in rows],
            "content_sha256": digest(rows),
        },
    )
    return {"path": str(path), "count": len(rows), "source": source}
