"""Build a line-by-line answer-exposure marking page for handed-off traces.

The offline cuts (25/50/75/100%) are prefixes of one provider trace, so each
provider trace is marked once and the marks apply to every cut. Online cuts
(256/512/1024 tokens) of one donor are nested the same way.

Usage:
  python scripts/build_trace_marking.py runs/qwen3_1_7b_4b_local_logiqa100_offline \
      --online runs/qwen3_1_7b_4b_local_logiqa100_online -o runs/trace_marking_logiqa100.html
"""
from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

SHORT = {"qwen3_1_7b": "1.7B", "qwen3_4b": "4B", "qwen3_8b": "8B"}
SENTENCE = re.compile(r"(?<=[.!?])[ \t]+(?=[\"'(A-Z0-9])")


def load(run):
    rows = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(Path(run, "records").glob("*.json"))]
    snap = json.loads(Path(run, "data_snapshot.json").read_text(encoding="utf-8"))
    return rows, {i["id"]: i for i in snap["items"]}, rows[0]["fingerprint"] if rows else ""


def segments(text, cut_points):
    """Split into paragraph/sentence lines; also split exactly at every cut point."""
    bounds = {0, len(text)} | {c for c in cut_points if 0 < c < len(text)}
    for m in re.finditer(r"\n+", text):
        bounds.update((m.start(), m.end()))
    for m in SENTENCE.finditer(text):
        bounds.add(m.end())
    cuts = sorted(bounds)
    out = []
    for a, b in zip(cuts, cuts[1:]):
        if text[a:b].strip():
            out.append([a, b])
    return out


def result(row):
    ev = row.get("evaluation") or {}
    return {"answer": ev.get("answer"), "correct": ev.get("correct")}


def detect_mode(rows):
    return "tenstep" if any(r["condition"] == "solo_steps" for r in rows) else "offline"


def build_units(rows, items, mode, solo):
    units = []
    if mode == "offline":
        traces = {(r["item_id"], r["receiver"]): r for r in rows if r["condition"] == "solo_on"}
        groups = defaultdict(list)
        for r in rows:
            if r["condition"] in ("handoff", "self") and r.get("prefix"):
                groups[(r["item_id"], r["provider"])].append(r)
        for (item_id, provider), recs in sorted(groups.items()):
            src = traces[(item_id, provider)]
            base = src["trace"]["text"]
            units.append(make_unit(mode, item_id, provider, base, recs, items, solo,
                                   provider_answer=result(src), key=lambda r: r["ratio"],
                                   label=lambda r: f"{round(r['ratio'] * 100)}%"))
    elif mode == "tenstep":
        traces = {(r["item_id"], r["receiver"]): r for r in rows if r["condition"] == "solo_steps"}
        groups = defaultdict(list)
        for r in rows:
            if r["condition"] in ("handoff", "handoff_fg", "self", "self_fg") and r["status"] == "completed"                     and r.get("prefix"):
                groups[(r["item_id"], r["provider"])].append(r)
        for (item_id, provider), recs in sorted(groups.items()):
            src = traces[(item_id, provider)]
            base = max((c["text"] for c in src["cuts"].values() if c.get("text")), key=len)
            units.append(make_unit(mode, item_id, provider, base, recs, items, solo,
                                   provider_answer=result(src), key=lambda r: r["step"],
                                   label=lambda r: f"Step {r['step']}"))
    else:
        groups = defaultdict(list)
        for r in rows:
            if r["condition"] == "online_handoff" and r.get("prefix"):
                groups[(r["item_id"], r["provider"])].append(r)
        for (item_id, provider), recs in sorted(groups.items()):
            base = max((r["prefix"]["text"] for r in recs), key=len)
            units.append(make_unit(mode, item_id, provider, base, recs, items, solo,
                                   provider_answer=None, key=lambda r: r["budget"],
                                   label=lambda r: f"{r['budget']} tok"))
    return units


def make_unit(mode, item_id, provider, base, recs, items, solo, provider_answer, key, label):
    item = items[item_id]
    cuts = defaultdict(lambda: {"results": []})
    evidence = {}
    for r in sorted(recs, key=key):
        text = r["prefix"]["text"]
        if not base.startswith(text):
            raise ValueError(f"{item_id}: cut is not a prefix of the provider trace")
        c = cuts[key(r)]
        c.update(label=label(r), end=len(text), tokens=r["prefix"].get("tokens") or r["prefix"].get("token_count"))
        c["results"].append({"condition": r["condition"], "receiver": SHORT.get(r["receiver"], r["receiver"]),
                             "receiver_id": r["receiver"], **result(r)})
        for e in (r.get("exposure") or {}).get("evidence", []):
            if "start_char" not in e:
                continue
            evidence[(e["start_char"], e["end_char"])] = {
                "s": e["start_char"], "e": e["end_char"], "v": e["value"], "g": e.get("matches_gold"),
                "strong": e.get("strength") != "mention", "p": e.get("pattern")}
    cut_list = [dict(v, key=k) for k, v in sorted(cuts.items())]
    options = re.findall(r"^\(([A-J])\)", item["question"], flags=re.M) or list("ABCD")
    baseline = {SHORT.get(m, m): {c: solo.get((c, item_id, m)) for c in ("solo_off", "solo_on")}
                for m in {r["receiver"] for r in recs} | {provider}}
    return {
        "id": f"{mode}|{item_id}|{provider}", "mode": mode, "item_id": item_id,
        "provider": SHORT.get(provider, provider), "question": item["question"], "gold": item.get("answer") or recs[0].get("gold"),
        "options": options, "text": base, "lines": segments(base, [c["end"] for c in cut_list]),
        "cuts": cut_list, "evidence": sorted(evidence.values(), key=lambda e: e["s"]),
        "provider_answer": provider_answer, "baseline": baseline,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("offline")
    ap.add_argument("--online")
    ap.add_argument("--marks", "--claude", help="JSONL cache of Claude and/or Codex judgments")
    ap.add_argument("-o", "--output", required=True)
    args = ap.parse_args()
    rows, items, fingerprint = load(args.offline)
    solo = {(r["condition"], r["item_id"], r["receiver"]): result(r)
            for r in rows if r["condition"] in ("solo_on", "solo_off")}
    units = build_units(rows, items, detect_mode(rows), solo)
    sources = [args.offline]
    if args.online:
        orows, oitems, _ = load(args.online)
        units += build_units(orows, {**items, **oitems}, "online", solo)
        sources.append(args.online)
    payload = {"fingerprint": fingerprint, "sources": [Path(s).name for s in sources], "units": units}
    if args.marks:
        from claude_mark_traces import to_page_marks
        cached = [json.loads(x) for x in Path(args.marks).read_text(encoding="utf-8").splitlines() if x.strip()]
        known = {u["id"] for u in units}
        payload["preset"] = to_page_marks([r for r in cached if r["id"] in known])
    template = Path(__file__).with_name("trace_marking_template.html").read_text(encoding="utf-8")
    data = json.dumps(payload, ensure_ascii=False).replace("</", "<\\/")
    Path(args.output).write_text(template.replace("/*__DATA__*/null", data), encoding="utf-8")
    n_lines = sum(len(u["lines"]) for u in units)
    print(json.dumps({"units": len(units), "lines": n_lines, "preset": len(payload.get("preset", {})),
                      "output": args.output}, ensure_ascii=False))


if __name__ == "__main__":
    main()
