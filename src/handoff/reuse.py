"""Rebuild cuts in a new run while preserving verified solo generations and failures."""

import ast
import copy
from .locks import flock
import hashlib
from pathlib import Path
import shutil

from .core import MODELS, atomic_json, cut_trace, digest, parse_trace, read_json
from .exposure import exposure_audit
from .prefix_budget import NoUsablePrefixError


SOLOS = ("solo_on", "solo_off")


def file_sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def generation_contract(code):
    """Compare generation code; omit only the reviewed cut/orchestration changes."""
    modules = {}
    omit = {"core": {"cut_trace", "_sentence_budget_count"},
            "runner": {"run", "offline_handoffs", "validate_config"}}
    package = Path(code) / "src/handoff"
    names = ["core", "runner", "backend", "contracts", "data", "exposure", "plan"]
    if (package / "numeric_exposure.py").is_file():
        names.append("numeric_exposure")
    for name in names:
        tree = ast.parse((package / (name + ".py")).read_text())
        tree.body = [n for n in tree.body
                     if not (isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
                             and n.name in omit.get(name, set()))
                     and not (isinstance(n, ast.ImportFrom) and n.module == "prefix_budget")]
        if name == "runner":
            for node in tree.body:
                if isinstance(node, ast.ImportFrom) and node.module == "backend":
                    node.names = [n for n in node.names if n.name != "MockTokenizer"]
        modules[name] = ast.dump(tree, include_attributes=False)
    return digest(modules)


def audit_solo_reuse(directory, manifest, records):
    """Recheck imported raw outputs, timing/cost, failures and immutable origin files."""
    errors = []

    def issue(message):
        errors.append({"code": "solo_reuse", "message": message})

    metadata = manifest.get("solo_reuse")
    if not metadata:
        if any(r.get("generation_origin") for r in records.values()):
            issue("재사용 출처가 있는데 실행의 출처 목록이 없습니다")
        return errors
    try:
        report = read_json(Path(directory) / "solo_reuse.json")
        if digest(report) != metadata["report_digest"]:
            raise ValueError("단독 결과 재사용 목록의 해시가 다릅니다")
        source = Path(report["source_directory"])
        bundled = Path(directory) / "inputs/reused_solos"
        if file_sha(bundled / "manifest.json") != report["source_manifest_sha256"]:
            raise ValueError("보존한 원본 manifest가 변경됐습니다")
        if source.exists() and file_sha(source / "manifest.json") != report["source_manifest_sha256"]:
            raise ValueError("기존 실행의 원본 manifest가 변경됐습니다")
        for case_id, origin in report["records"].items():
            row = records.get(case_id)
            if row is None:
                raise ValueError("재사용한 단독 기록이 누락됐습니다: " + case_id)
            if row.get("generation_origin") != origin or row.get("condition") not in SOLOS:
                raise ValueError("단독 결과의 원본 출처가 다릅니다: " + case_id)
            path = bundled / "records" / (case_id + ".json")
            original = read_json(path)
            if file_sha(path) != origin["source_file_sha256"] or digest(original) != origin[
                "source_record_digest"
            ]:
                raise ValueError("보존한 원본 단독 기록이 변경됐습니다: " + case_id)
            external = source / "records" / (case_id + ".json")
            if source.exists() and file_sha(external) != origin["source_file_sha256"]:
                raise ValueError("기존 실행의 원본 단독 기록이 변경됐습니다: " + case_id)
            ignored = {"fingerprint", "cuts", "generation_origin"}
            if {k: v for k, v in row.items() if k not in ignored} != {
                k: v for k, v in original.items() if k not in ignored
            }:
                raise ValueError("재사용한 생성 원문·시간·토큰·채점·실패가 변경됐습니다: " + case_id)
        unexpected = {key for key, row in records.items() if row.get("generation_origin")}
        if unexpected != set(report["records"]):
            raise ValueError("실제 재사용 기록과 출처 목록이 다릅니다")
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
        issue(str(error))
    return errors


def rebuild_solos(source, output, config_path, source_code):
    """Import all saved solos, never handoff answers; unfinished solos remain planned."""
    from .audit import audit_run
    from .backend import MockTokenizer
    from .data import load_items
    from .prefix_budget import BOUNDED_BOUNDARIES
    from .runner import Store, locked, runtime_info, validate_config

    source, output, source_code = map(lambda p: Path(p).resolve(), (source, output, source_code))
    if source == output or source in output.parents or output in source.parents or output.exists():
        raise ValueError("원본과 분리된 새 결과 폴더가 필요합니다")
    config = validate_config(read_json(config_path))
    if config["boundary"] not in BOUNDED_BOUNDARIES:
        raise ValueError("새 전달문에는 토큰 상한을 지키는 절단 방식이 필요합니다")
    old = read_json(source / "manifest.json")
    if old.get("solo_reuse"):
        raise ValueError("원래 생성한 단독 기록만 재사용할 수 있습니다. 연쇄 재사용은 지원하지 않습니다")
    if {k: v for k, v in old["config"].items() if k != "boundary"} != {
        k: v for k, v in config.items() if k != "boundary"
    }:
        raise ValueError("절단 방식 외 실험 설정이 달라 단독 결과를 재사용할 수 없습니다")
    if old["runtime"] != runtime_info():
        raise ValueError("원본 생성과 현재 실행 환경이 다릅니다. 단독 결과 재사용을 중단합니다")
    if old["models"] != {key: vars(MODELS[key]) for key in config["models"]}:
        raise ValueError("모델 또는 고정 revision이 원본 생성과 다릅니다")
    old_code = {p.name: p.read_text() for p in sorted((source_code / "src/handoff").glob("*.py"))}
    if digest(old_code) != old["code_digest"]:
        raise ValueError("원본 생성 코드와 지정한 원본 checkout이 다릅니다")
    contract = generation_contract(source_code)
    if contract != generation_contract(Path(__file__).resolve().parents[2]):
        raise ValueError("풀이 생성 코드가 변경돼 단독 결과를 재사용할 수 없습니다")
    data = source / "inputs/items.jsonl"
    items = load_items(data)
    if digest(items) != old["data_digest"]:
        raise ValueError("원본 문항과 저장된 생성 결과의 문항이 다릅니다")
    with (source / ".lock").open("rb") as original_lock:
        try:
            flock(original_lock, shared=True, blocking=False)
        except BlockingIOError as error:
            raise ValueError("원본 실행이 아직 사용 중입니다. 먼저 해당 실행을 중단하세요") from error
        with locked(output):
            source_audit = audit_run(source, output=output / "source_audit.json", require_complete=False)
            if not source_audit["integrity_ok"]:
                raise ValueError("원본 기록의 원문·채점·출처 검사에 실패했습니다")
            store = Store(output, config, items, old["backend"], old.get("data_metadata"))
            store.register_plan()
            (output / "inputs").mkdir()
            bundled = output / "inputs/reused_solos"
            (bundled / "records").mkdir(parents=True)
            shutil.copy2(source / "manifest.json", bundled / "manifest.json")
            shutil.copy2(data, output / "inputs/items.jsonl")
            if Path(str(data) + ".meta.json").exists():
                shutil.copy2(Path(str(data) + ".meta.json"), output / "inputs/items.jsonl.meta.json")
            shutil.copy2(config_path, output / "run_config.json")
            report = {
                "schema_version": 1, "source_directory": str(source),
                "source_manifest_sha256": file_sha(source / "manifest.json"),
                "source_fingerprint": old["fingerprint"],
                "source_code_digest": old["code_digest"], "generation_contract": contract,
                "records": {}, "imported_solo_records": 0, "new_generation_count": 0,
                "reused_handoff_records": 0,
                "note": "단독 원문·생성 비용·실패를 보존하고 전달문만 새로 만듭니다. 이식 답변은 재사용하지 않습니다.",
            }
            tokenizers = {}
            for path in sorted((source / "records").glob("*.json")):
                row = read_json(path)
                if row["condition"] not in SOLOS:
                    continue
                shutil.copy2(path, bundled / "records" / path.name)
                key, spec = row["receiver"], MODELS[row["receiver"]]
                if key not in tokenizers:
                    if old["synthetic"]:
                        tokenizers[key] = MockTokenizer()
                        tokenizers[key].family = spec.family
                    else:
                        from transformers import AutoTokenizer

                        tokenizers[key] = AutoTokenizer.from_pretrained(
                            spec.repo, revision=spec.revision, trust_remote_code=False,
                        )
                tokenizer = tokenizers[key]
                if tokenizer.decode(row["generation"]["ids"], skip_special_tokens=False) != row[
                    "generation"
                ]["raw_text"]:
                    raise ValueError("원본 생성 토큰 ID와 원문이 다릅니다: " + path.name)
                rebuilt = copy.deepcopy(row)
                if row["condition"] == "solo_on":
                    trace = parse_trace(
                        row["generation"]["ids"], tokenizer, spec, row["prompt"],
                        allow_empty=config.get("source_failure_policy") == "record",
                    )
                    if trace != row["trace"]:
                        raise ValueError("원본 토큰에서 다시 읽은 풀이가 저장된 풀이와 다릅니다")
                    rebuilt["cuts"] = {}
                    if trace["status"] == "complete":
                        for ratio in sorted(set(config["ratios"] + config["self_ratios"])):
                            try:
                                cut = cut_trace(trace["ids"], tokenizer, ratio, config["boundary"])
                                if store.strict:
                                    item = next(i for i in items if i["id"] == row["item_id"])
                                    cut["exposure"] = exposure_audit(cut["text"], item["answer"], item["kind"])
                                rebuilt["cuts"][str(ratio)] = cut
                            except NoUsablePrefixError as error:
                                rebuilt["cuts"][str(ratio)] = {"error": str(error)}
                origin = {
                    "kind": "reused_solo", "source_fingerprint": old["fingerprint"],
                    "source_record_digest": digest(row), "source_file_sha256": file_sha(path),
                }
                rebuilt["generation_origin"] = origin
                for field in ("key", "fingerprint", "synthetic"):
                    rebuilt.pop(field, None)
                store.save(row["key"], rebuilt)
                report["records"][path.stem] = origin
                report["imported_solo_records"] += 1
            atomic_json(output / "solo_reuse.json", report)
            manifest = read_json(output / "manifest.json")
            manifest["solo_reuse"] = {"report_digest": digest(report)}
            atomic_json(output / "manifest.json", manifest)
            audit = audit_run(output, require_complete=False)
            if not audit["ok"]:
                raise ValueError("전달문을 다시 만든 결과의 검사에 실패했습니다. 새 audit.json을 확인하세요")
            return {"output": str(output), "imported_solo_records": report["imported_solo_records"],
                    "prefix_budget_ok": audit["prefix_budget_ok"],
                    "new_generation_count": 0, "reused_handoff_records": 0}
