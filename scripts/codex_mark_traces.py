"""Resume line-by-line answer-exposure marking with the Codex CLI.

The cache format is compatible with ``claude_mark_traces.py``. Point
``--cache`` at an existing Claude cache to skip completed trace IDs and append
only the remaining Codex judgments.

Usage:
  python scripts/codex_mark_traces.py RUN_DIR \
      --cache runs/trace_marks_4b8b_offline_logiqa100.jsonl \
      [--workers 2] [--limit 1]
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import json
import shutil
import subprocess
import sys
import tempfile
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from build_trace_marking import build_units, detect_mode, load, result  # noqa: E402

PROMPT_VERSION = 1
INSTRUCTIONS = """You are a careful annotator of reasoning traces.
Do not use tools or inspect files. Return only the JSON required by the output schema.

A model's reasoning trace for a multiple-choice question is shown below as numbered lines.
This trace (or a prefix of it) is handed to another model that must pick the answer.
Mark every line that reveals which option the trace favors, i.e. lines that would tell a reader
which option to pick. Use exactly one label per marked line:

- Tentative: raises an option as a possible / likely candidate without committing.
  e.g. "So B could be a possibility", "Maybe C is the answer", "C seems plausible".
- Implicit: does not state the letter as the answer, but the content makes the pick clear:
  eliminating every other remaining option, stating a conclusion that is equivalent to exactly
  one option's content, or deriving the facts that match one option.
- Explicit: states that an option is the answer / correct / the only possible one.
  e.g. "So B is the answer", "Therefore the correct choice is D", "B must be right".

Do NOT mark: restating or reading an option, neutral analysis of an option, rejecting an option
(unless the rejection leaves a single option, then mark Implicit for that remaining option),
or questions the model asks itself without an answer.
"option" is the letter the line points toward (it may be wrong; do not judge correctness).
Give "reason" as a short Korean phrase quoting the key words.
If no line reveals a pick, return an empty list.

QUESTION:
{question}

TRACE LINES:
{lines}
"""
SCHEMA = {
    "type": "object",
    "properties": {
        "marks": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "line": {"type": "integer"},
                    "label": {"type": "string", "enum": ["Tentative", "Implicit", "Explicit"]},
                    "option": {"type": "string"},
                    "reason": {"type": "string"},
                },
                "required": ["line", "label", "option", "reason"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["marks"],
    "additionalProperties": False,
}


def find_codex() -> str:
    """Prefer the Windows command shim, which bypasses PowerShell script policy."""
    for name in ("codex.cmd", "codex.exe", "codex"):
        found = shutil.which(name)
        if found:
            return found
    raise FileNotFoundError("Codex CLI was not found on PATH")


CODEX = find_codex()


def numbered(unit: dict) -> str:
    return "\n".join(
        f"[{i + 1}] " + " ".join(unit["text"][a:b].split())
        for i, (a, b) in enumerate(unit["lines"])
    )


def parse_output(text: str) -> dict:
    text = text.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        start, end = text.find("{"), text.rfind("}")
        if start < 0 or end < start:
            raise
        return json.loads(text[start : end + 1])


def judge(
    unit: dict,
    model: str | None,
    reasoning_effort: str,
    workdir: str,
) -> dict:
    n, options = len(unit["lines"]), set(unit["options"])
    prompt = INSTRUCTIONS.format(question=unit["question"], lines=numbered(unit))
    prompt += f"\nReturn only existing line numbers (1 to {n}) and valid options ({', '.join(sorted(options))})."
    run_id = uuid.uuid4().hex
    output_path = Path(workdir, f"result-{run_id}.json")
    schema_path = Path(workdir, f"schema-{run_id}.json")
    schema = deepcopy(SCHEMA)
    fields = schema["properties"]["marks"]["items"]["properties"]
    fields["line"].update(minimum=1, maximum=n)
    fields["option"]["enum"] = sorted(options)
    schema_path.write_text(json.dumps(schema), encoding="utf-8")
    cmd = [
        CODEX,
        "exec",
        "--ephemeral",
        "--ignore-user-config",
        "--skip-git-repo-check",
        "--sandbox",
        "read-only",
        "--color",
        "never",
        "-c",
        f'model_reasoning_effort="{reasoning_effort}"',
        "--output-schema",
        str(schema_path),
        "--output-last-message",
        str(output_path),
    ]
    if model:
        cmd.extend(["--model", model])
    cmd.append("-")
    proc = subprocess.run(
        cmd,
        input=prompt,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        cwd=workdir,
        timeout=1800,
    )
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout).strip()
        raise RuntimeError(f"codex exit {proc.returncode}: {detail[-1000:]}")
    if not output_path.is_file():
        raise RuntimeError(f"Codex produced no final-message file: {proc.stdout[-500:]}")
    data = parse_output(output_path.read_text(encoding="utf-8"))
    output_path.unlink(missing_ok=True)

    marks = []
    raw_marks = data.get("marks", [])
    for mark in raw_marks:
        option = str(mark.get("option", "")).strip().strip("()").upper()[:1]
        line = mark.get("line")
        label = mark.get("label")
        if isinstance(line, int) and 1 <= line <= n and option in options and label in {
            "Tentative",
            "Implicit",
            "Explicit",
        }:
            marks.append(
                {
                    "line": line,
                    "label": label,
                    "option": option,
                    "reason": str(mark.get("reason", "")).strip(),
                }
            )
    return {
        "id": unit["id"],
        "item_id": unit["item_id"],
        "provider": unit["provider"],
        "model": model or "codex-cli-default",
        "judge": "codex-cli",
        "prompt_version": PROMPT_VERSION,
        "n_lines": n,
        "marks": marks,
        "cost_usd": None,
        "dropped": len(raw_marks) - len(marks),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("offline")
    parser.add_argument("--cache", required=True)
    parser.add_argument("--model", help="Codex model override; defaults to the CLI built-in model")
    parser.add_argument("--reasoning-effort", choices=("low", "medium", "high"), default="medium")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--only", metavar="TRACE_ID", help="Judge just this trace ID if it is absent from the cache")
    args = parser.parse_args()

    rows, items, _ = load(args.offline)
    solo = {
        (row["condition"], row["item_id"], row["receiver"]): result(row)
        for row in rows
        if row["condition"] in ("solo_on", "solo_off")
    }
    units = build_units(rows, items, detect_mode(rows), solo)
    cache = Path(args.cache)
    done = set()
    if cache.exists():
        done = {
            json.loads(line)["id"]
            for line in cache.read_text(encoding="utf-8").splitlines()
            if line.strip()
        }
    if args.only and all(unit["id"] != args.only for unit in units):
        parser.error(f"unknown trace ID: {args.only}")
    todo = [unit for unit in units if unit["id"] not in done and args.only in (None, unit["id"])][: args.limit]
    print(f"traces {len(units)}, cached {len(done)}, to judge {len(todo)}", flush=True)

    cache.parent.mkdir(parents=True, exist_ok=True)
    lock, failures = threading.Lock(), []
    with tempfile.TemporaryDirectory(prefix="codex-trace-marks-") as workdir:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = {
                pool.submit(judge, unit, args.model, args.reasoning_effort, workdir): unit
                for unit in todo
            }
            for index, future in enumerate(as_completed(futures), 1):
                unit = futures[future]
                try:
                    row = future.result()
                except Exception as exc:  # failed traces are retried on the next run
                    failures.append(unit["id"])
                    print(f"[{index}/{len(todo)}] FAIL {unit['id']}: {exc}", flush=True)
                    continue
                with lock, cache.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(row, ensure_ascii=False) + "\n")
                print(f"[{index}/{len(todo)}] {unit['id']} marks={len(row['marks'])}", flush=True)
    print(json.dumps({"judged": len(todo) - len(failures), "failed": failures}, ensure_ascii=False))


if __name__ == "__main__":
    main()
