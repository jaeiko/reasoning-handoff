"""Fast replay of the full LogiQA online experiment (600 handoffs, Qwen3-4B <-> Qwen3-8B).

Nothing is generated here. Every row is read from the records saved by the GPU runs, and the
answers, the options each draft discussed and the rule are worked out again from the raw text.

    python replay_all.py                # about one minute
    python replay_all.py --seconds 30
"""
import argparse, collections, json, os, shutil, sys, time
from concurrent.futures import ThreadPoolExecutor

sys.dont_write_bytecode = True
from live_handoff import C  # also puts the analysis folder on sys.path
from common import RUNS, final_answer, options_discussed, questions

CAPS = (256, 512, 1024)
MODES = ("answer now", "keep reasoning", "our rule")


def read(path):
    r = json.loads(path.read_text(encoding="utf-8"))
    if r["condition"] not in ("online_handoff", "online_handoff_fg"):
        return None
    question, donor, output = questions()[r["item_id"]], r.get("donor_generation") or {}, r.get("generation") or {}
    draft = (r.get("prefix") or {}).get("text") or ""
    return dict(
        key=(r["budget"], r["item_id"], r["provider"], r["receiver"]), more=r["condition"].endswith("_fg"), record=path.stem[:8],
        usable=r["status"] == "completed", finished=r.get("donor_trace_status") == "complete", draft=draft,
        seen=options_discussed(draft, question["question"]), gold=question["answer"], answer=final_answer(output.get("raw_text")),
        draft_tokens=donor.get("output_tokens") or 0, tokens=output.get("output_tokens") or 0, seconds=r.get("online_end_to_end_seconds") or 0,
    )


def handoffs():
    """One entry per handoff: the same draft, answered now and after more reasoning."""
    files = [f for run in ("online_now", "online_cont_a", "online_cont_b") for f in (RUNS[run] / "records").glob("*.json")]
    with ThreadPoolExecutor(8) as pool:
        rows = [r for r in pool.map(read, files) if r]
    found = collections.defaultdict(dict)
    for r in rows:
        found[r["key"]]["more" if r["more"] else "now"] = r
    order = {item: i for i, item in enumerate(questions())}
    out = [found[k] for k in sorted(found, key=lambda k: (k[0], order[k[1]], k[2]))]
    for pair in out:
        if len(pair) != 2 or pair["now"]["draft"] != pair["more"]["draft"]:
            sys.exit(f"Records do not match for {pair}")
    return out


def rule(now):
    return "now" if now["finished"] or len(now["seen"]) == 4 else "more"


def paint(text, color):
    return C[color] + text + C["off"]


def mark(r):
    good = r["answer"] == r["gold"]
    return paint(f"{r['answer'] or '-'} {'ok' if good else 'x ':<2}", "green" if good else "red")


HEADER = paint(f"{'   REPLAY of saved records':<70}| correct so far\n{'handoff':>9}  {'question':<9}{'direct.':<8}{'draft':<11}{'options':<8}"
               f"{'now':<6}{'more':<12}{'rule':<5}|  now  more  rule", "blue")


def main():
    parser = argparse.ArgumentParser(description="Fast replay of the saved LogiQA handoffs")
    parser.add_argument("--seconds", type=float, default=60, help="length of the replay")
    args = parser.parse_args()
    if args.seconds < 0:
        parser.error("--seconds cannot be negative")
    os.system("")
    width = max(80, min(shutil.get_terminal_size((104, 30)).columns - 1, 104))
    bar = "=" * width
    print(paint(f"{bar}\n FULL RUN, REPLAYED FAST   100 LogiQA questions x 2 directions x 3 draft caps = 600 handoffs\n{bar}", "bold"))
    print(paint(" REPLAY of saved records. Qwen3-4B and 8B ran earlier on NVIDIA A100 GPUs. Nothing is generated.", "yellow"))
    print(paint(" reading the raw records ...", "dim"), flush=True)
    data = handoffs()
    gpu_hours = sum(p[m]["seconds"] for p in data for m in ("now", "more")) / 3600
    print(paint(f" {len(data)} handoffs, {gpu_hours:.1f} hours of GPU time, shown in about {args.seconds:.0f} s", "dim"))

    score, tokens, used, index = collections.Counter(), collections.Counter(), 0, 0
    slow = min(6, len(data))  # the first rows go slowly so the columns can be read
    intro = min(0.5, args.seconds / 40)
    pause = max(0, args.seconds - slow * intro) / max(1, len(data) - slow)
    due = time.perf_counter()
    for cap in CAPS:
        stage, split = [p for p in data if p["now"]["key"][0] == cap], collections.defaultdict(lambda: [0, 0, 0])
        print(paint(f"\n--- DRAFT CAP {cap} TOKENS ".ljust(width + 1, "-"), "bold"))
        for row, pair in enumerate(stage):
            if row % 25 == 0:  # repeat the column names, they scroll away quickly
                print(HEADER, flush=True)
            now, more = pair["now"], pair["more"]
            index += 1
            _, item, provider, receiver = now["key"]
            head = f"{index:>5}/{len(data)}  Q{item.split('/')[-1]:<8}{provider[6:].upper()}->{receiver[6:].upper():<4}"
            if not (now["usable"] and more["usable"]):
                print(head + paint("empty draft, the handoff failed", "yellow"), flush=True)
            else:
                used += 1
                pick = rule(now)
                for name, r in zip(MODES, (now, more, pair[pick])):
                    score[name] += r["answer"] == r["gold"]
                    tokens[name] += now["draft_tokens"] + r["tokens"]
                if not now["finished"]:
                    group = split["all four covered" if len(now["seen"]) == 4 else "options left"]
                    for i, value in enumerate((1, now["answer"] == now["gold"], more["answer"] == more["gold"])):
                        group[i] += value
                gained = (more["answer"] == more["gold"]) - (now["answer"] == now["gold"])
                note = paint(" + gained", "green") if gained > 0 else paint(" - lost", "red") if gained < 0 else ""
                shown = "".join(x if x in now["seen"] else "-" for x in "ABCD")
                print(head + f"{now['draft_tokens']:>4} {'end' if now['finished'] else 'cut':<6}" + paint(f"{shown:<8}", "yellow") + mark(now) + "  " + mark(more)
                      + paint(f" +{more['tokens']:<6}", "dim") + f"{pick:<5}" + paint("|", "dim")
                      + paint("".join(f"{score[m]:>5} " for m in MODES), "bold") + note, flush=True)
            due += intro if index <= slow else pause
            time.sleep(max(0, due - time.perf_counter()))
        for name in ("options left", "all four covered"):
            n, a, b = split[name]
            print(paint(f"   unfinished drafts, {name:<17} {n:>3}   correct: answer now {a:>3} -> keep reasoning {b:>3}", "yellow"))

    print(paint(f"\n--- RESULT   {used} usable handoffs, {len(data) - used} empty drafts ".ljust(width + 1, "-"), "bold"))
    print(paint(f"   {'':<18}{'correct':>9}{'mean tokens':>14}", "dim"))
    for name in MODES:
        print(paint(f"   {name:<18}{score[name]:>9}{tokens[name] / used:>14,.0f}", "green" if name == "our rule" else "off"))
    saved = 100 * (1 - tokens["our rule"] / tokens["keep reasoning"])
    print(paint(f"\n   Our rule against always reasoning: {score['our rule']} against {score['keep reasoning']} correct, {saved:.1f}% fewer tokens", "bold"))
    print(paint("   Replay of saved runs. We found the rule in this same data, so it needs a test on new questions.", "dim"))


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print(C["off"] + "\nstopped")
