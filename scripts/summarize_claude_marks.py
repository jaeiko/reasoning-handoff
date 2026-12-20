"""Receiver accuracy and transitions by gold-answer exposure in the handed-off part (Claude marks).

Usage: python scripts/summarize_claude_marks.py <run_dir> <claude_cache.jsonl>
"""
from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from build_trace_marking import build_units, detect_mode, load, result  # noqa: E402

LV = {"Tentative": 1, "Implicit": 2, "Explicit": 3}
NAMES = ["없음", "T", "I", "E"]
CNAME = {"handoff": "", "self": "self ", "handoff_fg": "fg ", "self_fg": "self fg "}


def main():
    run, cache = sys.argv[1], sys.argv[2]
    rows, items, _ = load(run)
    solo = {(r["condition"], r["item_id"], r["receiver"]): result(r)
            for r in rows if r["condition"] in ("solo_on", "solo_off")}
    units = build_units(rows, items, detect_mode(rows), solo)
    marks = {}
    for line in Path(cache).read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            marks[r["id"]] = r["marks"]
    groups = defaultdict(lambda: defaultdict(Counter))
    order = {}
    for u in units:
        if u["id"] not in marks:
            continue
        for c in u["cuts"]:
            last = sum(1 for a, b in u["lines"] if b <= c["end"])
            g = max((LV[m["label"]] for m in marks[u["id"]] if m["line"] <= last and m["option"] == u["gold"]),
                    default=0)
            for r in c["results"]:
                b = (u["baseline"][r["receiver"]].get("solo_off") or {}).get("correct")
                t = "?" if b is None else "G" if not b and r["correct"] else "L" if b and not r["correct"] else "S"
                key = f"{CNAME.get(r['condition'], r['condition'] + ' ')}{u['provider']}→{r['receiver']} {c['label']}"
                order[key] = (r["condition"], u["provider"], c["key"])
                x = groups[key][NAMES[g]]
                x["n"] += 1
                x["ok"] += bool(r["correct"])
                x[t] += 1
    print(f"judged traces: {len(marks)} / {len(units)}")
    print("조건 | n | 정확도 | 노출없음 | T | I | E | I·E 제외 정확도   (각 칸: n 정확도 Gained/Lost)")
    for key in sorted(groups, key=lambda k: order[k]):
        g = groups[key]
        n = sum(g[k]["n"] for k in NAMES)
        ok = sum(g[k]["ok"] for k in NAMES)
        cells = []
        for k in NAMES:
            x = g[k]
            cells.append(f"{x['n']} {100 * x['ok'] / x['n']:.0f}% {x['G']}/{x['L']}" if x["n"] else "-")
        cn = g["없음"]["n"] + g["T"]["n"]
        co = g["없음"]["ok"] + g["T"]["ok"]
        clean = f"{100 * co / cn:.0f}% (n{cn})" if cn else "-"
        print(f"{key} | {n} | {100 * ok / n:.0f}% | " + " | ".join(cells) + f" | {clean}")


if __name__ == "__main__":
    main()
