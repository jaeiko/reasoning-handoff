"""Versioned repair of verified TeX defects; never rewrite a running input."""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path

from .core import digest, validate_text


SOURCE_REPO = "math-ai/aime25"
SOURCE_REVISION = "563bb8404243c5f09de6ec262f2db674fe5bce9b"
REPAIR_VERSION = "repair_known_aime25_tex_v2"
LEGACY_ITEMS_DIGEST = "6ac2c533e1ef12eb7d195db63c86b82a3196ebcdb0c20a575250eb8d21aac85e"
CORRECTED_ITEMS_DIGEST = "68978d233ccc8f915016a98bb22ffab744b4c80a9593e417a7d3380fc420743a"
# Canonical JSON digests, matching core.digest. A new source needs a new review.
KNOWN_REPAIRS = {
    "18": ("1e6ba68693895afbf894ee474a60b7ae68e641ab9f22a3340fd20f3e737229f4",
           "687ea944d4ba931d4663aa4238417e99ba082396796b6a255a22f1f47bdd3177", "\x0crac", "\\frac", 5),
    "19": ("9d60c86eff8bf8c3c77800027fa49200b7bb94cf615ec1c5d82785fec3b793f0",
           "5b61efc47daa13a8d346bac18c3d674b51764c76f2f1a51844c70c80bfc01760", "\triangle", "\\triangle", 1),
    "27": ("7eb5fb8b10c5f726498129ce2924bf7e0e83dd8a2f8e1b0c342b2b3770c6f6d9",
           "5d9a3a605ea34b74de1555a3e5c833859dd9aab5d15bb5e7a65d3e54f082e621", "\x0crac", "\\frac", 1),
}


def repair_question(question, source_id, *, revision):
    """Repair only exact known source strings, without consulting any answer."""
    if revision != SOURCE_REVISION:
        raise ValueError("검증한 AIME 원본 revision과 다릅니다")
    source_id = str(source_id)
    repair = None
    if source_id in KNOWN_REPAIRS:
        old, new, pattern, replacement, count = KNOWN_REPAIRS[source_id]
        if digest(question) != old or question.count(pattern) != count:
            raise ValueError(f"AIME {source_id}번 원문이 검증한 표기 오류와 다릅니다")
        question = question.replace(pattern, replacement)
        if digest(question) != new:
            raise ValueError("수식 표기 복원 결과가 검증한 원문과 다릅니다")
        repair = {"item_id": f"aime2025/test/{source_id}", "version": REPAIR_VERSION,
                  "original_question_digest": old, "corrected_question_digest": new,
                  "replacement_count": count, "restored_command": replacement}
    # Unlike formatted general text, this pinned AIME source has no legitimate
    # indentation tabs. A tab inside \\triangle was another escaped-TeX defect.
    if "\t" in question:
        raise ValueError(f"AIME {source_id}번의 예상하지 않은 탭 문자는 원문 검토가 필요합니다")
    try:
        validate_text(question)
    except ValueError as exc:
        raise ValueError(f"AIME {source_id}번: {exc}") from exc
    return question, repair


def repaired_source_metadata(source, repairs):
    value = copy.deepcopy(source)
    value["question_preprocessing"] = REPAIR_VERSION
    value["question_repairs"] = sorted(repairs, key=lambda r: r["item_id"])
    return value


def validate_source_metadata(source):
    expected = [{"item_id": f"aime2025/test/{source_id}", "version": REPAIR_VERSION,
                 "original_question_digest": old, "corrected_question_digest": new,
                 "replacement_count": count, "restored_command": replacement}
                for source_id, (old, new, _, replacement, count) in KNOWN_REPAIRS.items()]
    if (source.get("repo") != SOURCE_REPO or source.get("revision") != SOURCE_REVISION
            or source.get("split") != "test" or source.get("question_preprocessing") != REPAIR_VERSION
            or source.get("question_repairs") != expected):
        raise ValueError("AIME 입력 복원 버전·출처·문항별 수정 기록이 다릅니다")


def repair_frozen(source, output):
    """Create a new 30-item cohort from the known frozen legacy cohort."""
    source, output = Path(source).resolve(), Path(output).resolve()
    source_meta, output_meta = Path(str(source) + ".meta.json"), Path(str(output) + ".meta.json")
    if source == output or output.exists() or output_meta.exists():
        raise FileExistsError("기존 입력이나 메타데이터를 덮어쓰지 않습니다")
    source_bytes, meta_bytes = source.read_bytes(), source_meta.read_bytes()
    rows = [json.loads(line) for line in source_bytes.decode("utf-8").splitlines() if line.strip()]
    meta = json.loads(meta_bytes)
    expected_ids = {f"aime2025/test/{i}" for i in range(30)}
    if (len(rows) != 30 or {r["id"] for r in rows} != expected_ids
            or any(r["dataset"] != "aime2025" or r["kind"] != "integer" for r in rows)
            or digest(rows) != LEGACY_ITEMS_DIGEST
            or meta.get("content_sha256") != LEGACY_ITEMS_DIGEST
            or meta.get("count") != 30 or meta.get("ids") != [r["id"] for r in rows]):
        raise ValueError("검증한 기존 AIME 30문항 및 메타데이터와 다릅니다")
    provenance = meta.get("source", {})
    if (provenance.get("repo") != SOURCE_REPO or provenance.get("revision") != SOURCE_REVISION
            or provenance.get("split") != "test" or provenance.get("question_preprocessing")):
        raise ValueError("검증한 수정 전 AIME 출처와 다릅니다")
    fixed, repairs = copy.deepcopy(rows), []
    for row in fixed:
        row["question"], repair = repair_question(row["question"], row["id"].rsplit("/", 1)[1],
                                                revision=SOURCE_REVISION)
        if repair:
            repairs.append(repair)
    if digest(fixed) != CORRECTED_ITEMS_DIGEST:
        raise ValueError("수정한 30문항 집합이 검증한 입력과 다릅니다")
    changed = [a["id"] for a, b in zip(rows, fixed) if a != b]
    if set(changed) != {"aime2025/test/18", "aime2025/test/19", "aime2025/test/27"}:
        raise ValueError("예정하지 않은 문항이 바뀌었습니다")
    meta["source"] = repaired_source_metadata(provenance, repairs)
    meta["content_sha256"] = digest(fixed)
    meta["repair_provenance"] = {
        "version": REPAIR_VERSION, "original_content_digest": digest(rows),
        "source_file_sha256": hashlib.sha256(source_bytes).hexdigest(),
        "source_metadata_sha256": hashlib.sha256(meta_bytes).hexdigest(),
        "changed_item_ids": changed, "answers_ids_order_unchanged": True,
    }
    # All validation precedes writes. Existing files are never replaced.
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as handle:
        handle.write("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in fixed))
    with output_meta.open("x", encoding="utf-8") as handle:
        handle.write(json.dumps(meta, ensure_ascii=False, indent=2) + "\n")
    if source.read_bytes() != source_bytes or source_meta.read_bytes() != meta_bytes:
        raise ValueError("검토 도중 원본 입력이 외부에서 바뀌었습니다")
    return {"path": str(output), "count": 30, "content_sha256": digest(fixed),
            "changed_item_ids": changed, "source_preserved": True, "repair_version": REPAIR_VERSION}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, help="기존 aime2025.jsonl; 읽기 전용")
    parser.add_argument("--output", required=True, help="새 입력 파일; 기존 경로 사용 불가")
    args = parser.parse_args()
    print(json.dumps(repair_frozen(args.source, args.output), ensure_ascii=False))


if __name__ == "__main__":
    main()
