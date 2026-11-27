import fcntl
from pathlib import Path

import pytest

from handoff.audit import audit_run
from handoff.backend import MockBackend
from handoff.core import atomic_json, digest, read_json
from handoff.report import summarize
from handoff.reuse import generation_contract, rebuild_solos
from handoff.runner import run


ROOT = Path(__file__).parents[1]
DATA = ROOT / "tests/fixtures/synthetic.jsonl"


@pytest.fixture
def old_run(tmp_path):
    config = read_json(ROOT / "configs/pilot_qwen3_4b_8b_context.json")
    config["boundary"] = "sentence"
    cfg = tmp_path / "old.json"
    atomic_json(cfg, config)
    source = tmp_path / "old"
    run(cfg, DATA, source, "mock", "all", allow_legacy_boundary=True)
    (source / "inputs").mkdir()
    (source / "inputs/items.jsonl").write_bytes(DATA.read_bytes())
    return source


def rebuild(source, target, config=None):
    return rebuild_solos(source, target, config or ROOT / "configs/pilot_qwen3_4b_8b_context.json", ROOT)


def test_rebuild_preserves_all_solos_and_costs_but_regenerates_handoff_answers(old_run, tmp_path, monkeypatch):
    before = {p: p.read_bytes() for p in old_run.rglob("*") if p.is_file()}
    target = tmp_path / "new"
    result = rebuild(old_run, target)
    assert result["imported_solo_records"] == 8
    assert result["new_generation_count"] == result["reused_handoff_records"] == 0
    assert result["prefix_budget_ok"] is True
    imported = [read_json(p) for p in (target / "records").glob("*.json")]
    assert all(r["condition"] in ("solo_on", "solo_off") for r in imported)
    assert before == {p: p.read_bytes() for p in before}
    original_generate = MockBackend.generate
    generated_prompts = []

    def record_requests(self, prompt, *args, **kwargs):
        if "Reply with <answer>A</answer>." not in prompt:
            generated_prompts.append(prompt)
            assert not prompt.rstrip().endswith("<think>")
        return original_generate(self, prompt, *args, **kwargs)

    monkeypatch.setattr(MockBackend, "generate", record_requests)
    run(target / "run_config.json", target / "inputs/items.jsonl", target, "mock", "all")
    assert len(generated_prompts) == 20
    audit = audit_run(target)
    assert audit["ok"] and audit["complete"] and audit["prefix_budget_ok"]
    summarize(target, allow_synthetic=True)
    groups = read_json(target / "summary.json")["groups"]
    assert sum(g["reused_generation_records"] for g in groups) == 8
    assert before == {p: p.read_bytes() for p in before}


@pytest.mark.parametrize("mutation", ["generation", "source", "missing", "origin", "manifest"])
def test_reuse_tampering_is_reported_and_stops_before_any_model_work(old_run, tmp_path, monkeypatch, mutation):
    target = tmp_path / "new"
    rebuild(old_run, target)
    path = next((target / "records").glob("*.json"))
    row = read_json(path)
    if mutation == "generation":
        row["generation"]["generation_seconds"] = 0
        atomic_json(path, row)
    elif mutation == "source":
        original = old_run / "records" / path.name
        original.write_text(original.read_text() + "\n")
    elif mutation == "missing":
        path.unlink()
    elif mutation == "origin":
        row.pop("generation_origin")
        atomic_json(path, row)
    else:
        manifest = read_json(target / "manifest.json")
        manifest.pop("solo_reuse")
        atomic_json(target / "manifest.json", manifest)
    assert "solo_reuse" in {e["code"] for e in audit_run(target, require_complete=False)["errors"]}

    def forbidden(*args, **kwargs):
        pytest.fail("inconsistent reused evidence reached a model")

    monkeypatch.setattr("handoff.runner.initialize_model", forbidden)
    with pytest.raises(ValueError, match="원본 검사"):
        run(target / "run_config.json", target / "inputs/items.jsonl", target, "mock", "all")


def test_config_and_runtime_drift_reject_reuse_before_creating_output(old_run, tmp_path, monkeypatch):
    cfg = read_json(ROOT / "configs/pilot_qwen3_4b_8b_context.json")
    cfg["provider_max_new_tokens"] -= 1
    path = tmp_path / "changed.json"
    atomic_json(path, cfg)
    with pytest.raises(ValueError, match="실험 설정"):
        rebuild(old_run, tmp_path / "changed", path)
    assert not (tmp_path / "changed").exists()
    monkeypatch.setattr("handoff.runner.runtime_info", lambda: {"different": True})
    with pytest.raises(ValueError, match="실행 환경"):
        rebuild(old_run, tmp_path / "runtime")
    assert not (tmp_path / "runtime").exists()


def test_source_generation_code_drift_is_detected(old_run, tmp_path):
    path = tmp_path / "code/src/handoff"
    path.mkdir(parents=True)
    for source in (ROOT / "src/handoff").glob("*.py"):
        (path / source.name).write_text(source.read_text())
    code = path / "backend.py"
    code.write_text(code.read_text().replace('"<answer>A</answer>"', '"<answer>B</answer>"'))
    manifest = read_json(old_run / "manifest.json")
    manifest["code_digest"] = digest({p.name: p.read_text() for p in sorted(path.glob("*.py"))})
    atomic_json(old_run / "manifest.json", manifest)
    with pytest.raises(ValueError, match="풀이 생성 코드"):
        rebuild_solos(old_run, tmp_path / "new", ROOT / "configs/pilot_qwen3_4b_8b_context.json", tmp_path / "code")


def test_incomplete_solo_phase_can_continue_without_repeating_saved_questions(old_run, tmp_path):
    for path in (old_run / "records").glob("*.json"):
        row = read_json(path)
        if row["condition"] not in ("solo_on", "solo_off") or row["receiver"] == "qwen3_8b":
            path.unlink()
    target = tmp_path / "new"
    assert rebuild(old_run, target)["imported_solo_records"] == 4
    imported = {p: p.read_bytes() for p in (target / "records").glob("*.json")}
    run(target / "run_config.json", target / "inputs/items.jsonl", target, "mock", "all")
    assert audit_run(target)["ok"]
    assert imported == {p: p.read_bytes() for p in imported}


def test_active_source_and_existing_output_cannot_be_reused(old_run, tmp_path):
    with (old_run / ".lock").open("rb") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(ValueError, match="아직 사용 중"):
            rebuild(old_run, tmp_path / "new")
    with pytest.raises(ValueError, match="새 결과 폴더"):
        rebuild(old_run, old_run)


def test_bundled_originals_make_reuse_portable_and_remain_verified(old_run, tmp_path):
    target = tmp_path / "new"
    rebuild(old_run, target)
    old_run.rename(tmp_path / "moved_original")
    assert audit_run(target, require_complete=False)["ok"]
    bundled = next((target / "inputs/reused_solos/records").glob("*.json"))
    bundled.write_text(bundled.read_text() + "\n")
    assert "solo_reuse" in {e["code"] for e in audit_run(target, require_complete=False)["errors"]}


def test_generation_contract_ignores_only_reviewed_cut_changes(tmp_path):
    import shutil

    code = tmp_path / "code"
    shutil.copytree(ROOT / "src/handoff", code / "src/handoff", ignore=shutil.ignore_patterns("__pycache__"))
    original = generation_contract(code)
    path = code / "src/handoff/core.py"
    path.write_text(path.read_text().replace('"부분 trace의 출력 예산이 한 토큰보다 작습니다"', '"cut-only message"'))
    assert generation_contract(code) == original
    path.write_text(path.read_text().replace('"<think>"', '"<changed>"'))
    assert generation_contract(code) != original


@pytest.mark.parametrize("failure", ["empty", "unclosed"])
def test_empty_and_length_failures_are_preserved_without_selected_retries(tmp_path, monkeypatch, failure):
    original_generate = MockBackend.generate

    def generate(self, prompt, *args, **kwargs):
        output = original_generate(self, prompt, *args, **kwargs)
        if self.spec.key == "qwen3_4b" and prompt.rstrip().endswith("<think>"):
            raw = self.spec.closing + "<answer>A</answer>" if failure == "empty" else "Still reasoning."
            output.update(ids=self.tokenizer.encode(raw), raw_text=raw, text=raw,
                          output_tokens=len(self.tokenizer.encode(raw)),
                          finish_reason="answer_closed" if failure == "empty" else "length")
        return output

    monkeypatch.setattr(MockBackend, "generate", generate)
    config = read_json(ROOT / "configs/pilot_qwen3_4b_8b_context.json")
    config["boundary"] = "sentence"
    cfg = tmp_path / "old.json"
    atomic_json(cfg, config)
    source = tmp_path / "old"
    run(cfg, DATA, source, "mock", "all", allow_legacy_boundary=True)
    (source / "inputs").mkdir()
    (source / "inputs/items.jsonl").write_bytes(DATA.read_bytes())
    target = tmp_path / "new"
    rebuild(source, target)
    run(target / "run_config.json", target / "inputs/items.jsonl", target, "mock", "all")
    rows = [read_json(p) for p in (target / "records").glob("*.json")]
    failed = [r for r in rows if r["condition"] == "solo_on" and r["trace"]["status"] == failure]
    assert len(failed) == 2 and all(r["generation_origin"] for r in failed)
    assert sum(r["status"] == "invalid_source" for r in rows) == 10
    assert audit_run(target)["ok"]


def test_regrade_requires_closed_empty_trace_and_preserves_raw_answer(tmp_path, monkeypatch):
    generate = MockBackend.generate

    def empty_reasoning(self, prompt, *args, **kwargs):
        result = generate(self, prompt, *args, **kwargs)
        if prompt.rstrip().endswith("<think>"):
            raw = self.spec.closing + "<answer>A</answer>"
            ids = self.tokenizer.encode(raw)
            result.update(raw_text=raw, text=raw, ids=ids, output_tokens=len(ids), finish_reason="answer_closed")
        return result

    monkeypatch.setattr(MockBackend, "generate", empty_reasoning)
    config = read_json(ROOT / "configs/pilot_qwen3_4b_8b_context.json")
    config.update(source_failure_policy="abort", boundary="sentence")
    cfg, source, target = tmp_path / "old.json", tmp_path / "old", tmp_path / "new"
    atomic_json(cfg, config)
    run(cfg, DATA, source, "mock", "solo", allow_legacy_boundary=True)
    rebuild_solos(source, target, ROOT / "configs/pilot_qwen3_4b_8b_context.json", ROOT, data_path=DATA)
    report = read_json(target / "solo_reuse.json")
    assert report["regraded_records"]
    assert audit_run(target, require_complete=False)["ok"]
    for key, change in report["regraded_records"].items():
        assert change["trace_status"] == ["invalid_trace", "empty"]
        assert read_json(target / "records" / (key + ".json"))["generation"] == read_json(
            source / "records" / (key + ".json")
        )["generation"]

    # An internally consistent manifest digest cannot legitimize a false regrade claim.
    change["trace_status"] = ["complete", "empty"]
    atomic_json(target / "solo_reuse.json", report)
    manifest = read_json(target / "manifest.json")
    manifest["solo_reuse"]["report_digest"] = digest(report)
    atomic_json(target / "manifest.json", manifest)
    assert "solo_reuse" in {e["code"] for e in audit_run(target, require_complete=False)["errors"]}
