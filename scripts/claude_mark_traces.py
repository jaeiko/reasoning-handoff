"""Mark answer exposure line by line in offline provider traces with the Claude CLI.

Each provider trace is judged once (the 25/50/75/100% cuts are its prefixes).
Claude sees the question and the numbered trace lines but NOT the gold answer,
and labels lines that point toward an option as Tentative / Implicit / Explicit.
Results are cached per trace in a JSONL file, so the run can be resumed.

Usage:
  python scripts/claude_mark_traces.py runs/qwen3_1_7b_4b_local_logiqa100_offline \
      --cache runs/trace_marks_claude_logiqa100.jsonl [--limit 3] [--workers 4]
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from build_trace_marking import build_units, detect_mode, load, result  # noqa: E402

PROMPT_VERSION = 1
SYSTEM = "You are a careful annotator of reasoning traces. Reply only with the requested JSON."
INSTRUCTIONS = """A model's reasoning trace for a multiple-choice question is shown below as numbered lines.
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
    "properties": {"marks": {"type": "array", "items": {
        "type": "object",
        "properties": {"line": {"type": "integer"}, "label": {"enum": ["Tentative", "Implicit", "Explicit"]},
                       "option": {"type": "string"}, "reason": {"type": "string"}},
        "required": ["line", "label", "option", "reason"]}}},
    "required": ["marks"],
}

def find_claude():
    exe = Path(shutil.which("claude") or "claude")
    real = exe.parent / "node_modules/@anthropic-ai/claude-code/bin/claude.exe"
    return str(real) if real.is_file() else str(exe)


CLAUDE = find_claude()
SHORT_LABEL = {"Tentative": "T", "Implicit": "I", "Explicit": "E"}


def numbered(unit):
    return "\n".join(f"[{i + 1}] " + " ".join(unit["text"][a:b].split()) for i, (a, b) in enumerate(unit["lines"]))


def judge(unit, model, workdir):
    prompt = INSTRUCTIONS.format(question=unit["question"], lines=numbered(unit))
    cmd = [CLAUDE, "-p", "--model", model, "--output-format", "json", "--tools", "",
           "--no-session-persistence", "--setting-sources", "", "--system-prompt", SYSTEM,
           "--json-schema", json.dumps(SCHEMA)]
    proc = subprocess.run(cmd, input=prompt, capture_output=True, text=True, encoding="utf-8",
                          cwd=workdir, timeout=900)
    if proc.returncode != 0:
        raise RuntimeError(f"claude exit {proc.returncode}: {(proc.stderr or proc.stdout)[-500:]}")
    out = json.loads(proc.stdout)
    data = out.get("structured_output")
    if data is None:
        text = out.get("result", "")
        data = json.loads(text[text.find("{"):text.rfind("}") + 1])
    n, opts, marks = len(unit["lines"]), set(unit["options"]), []
    for m in data["marks"]:
        opt = str(m["option"]).strip().strip("()").upper()[:1]
        if 1 <= m["line"] <= n and opt in opts:
            marks.append({"line": m["line"], "label": m["label"], "option": opt, "reason": m["reason"]})
    return {"id": unit["id"], "item_id": unit["item_id"], "provider": unit["provider"], "model": model,
            "prompt_version": PROMPT_VERSION, "n_lines": n, "marks": marks,
            "cost_usd": out.get("total_cost_usd"), "dropped": len(data["marks"]) - len(marks)}


def to_page_marks(rows):
    """Convert cached judgments to the marking page's import format (0-based line keys)."""
    units = {}
    for r in rows:
        source = "codex" if r.get("judge") == "codex-cli" else "claude"
        name = {"claude": "Claude CLI", "codex": "Codex CLI"}[source]
        lines = {}
        for m in sorted(r["marks"], key=lambda m: "TIE".index(SHORT_LABEL[m["label"]]), reverse=True):
            line = str(m["line"] - 1)
            mark = {"l": SHORT_LABEL[m["label"]], "o": m["option"], "by": source, "why": m["reason"]}
            if line in lines:
                lines[line].setdefault("additional", []).append(mark)
            else:
                lines[line] = mark
        units[r["id"]] = {"done": True, "note": f"{name} ({r['model']}) 1차 판별", "lines": lines,
                          "by": source}
    return units


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("offline")
    ap.add_argument("--cache", required=True)
    ap.add_argument("--model", default="claude-sonnet-5-5")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int)
    args = ap.parse_args()
    rows, items, _ = load(args.offline)
    solo = {(r["condition"], r["item_id"], r["receiver"]): result(r)
            for r in rows if r["condition"] in ("solo_on", "solo_off")}
    units = build_units(rows, items, detect_mode(rows), solo)
    cache = Path(args.cache)
    done = set()
    if cache.exists():
        done = {json.loads(line)["id"] for line in cache.read_text(encoding="utf-8").splitlines() if line.strip()}
    todo = [u for u in units if u["id"] not in done][: args.limit]
    print(f"traces {len(units)}, cached {len(done)}, to judge {len(todo)}", flush=True)
    lock, failures, cost = threading.Lock(), [], 0.0
    with tempfile.TemporaryDirectory() as workdir, ThreadPoolExecutor(args.workers) as pool:
        futures = {pool.submit(judge, u, args.model, workdir): u for u in todo}
        for k, f in enumerate(as_completed(futures), 1):
            u = futures[f]
            try:
                r = f.result()
            except Exception as e:  # keep going; failed traces are retried on the next run
                failures.append(u["id"])
                print(f"[{k}/{len(todo)}] FAIL {u['id']}: {e}", flush=True)
                continue
            cost += r["cost_usd"] or 0
            with lock, cache.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
            print(f"[{k}/{len(todo)}] {u['id']} marks={len(r['marks'])} cost=${cost:.2f}", flush=True)
    print(json.dumps({"judged": len(todo) - len(failures), "failed": failures, "cost_usd": round(cost, 2)}))


if __name__ == "__main__":
    main()
