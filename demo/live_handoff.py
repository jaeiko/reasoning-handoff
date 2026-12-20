"""Reasoning handoff live demo.

A small model drafts, the draft is cut at a token cap, and a larger model finishes it twice from
the same draft: once answering at once, once continuing the reasoning. Prompts, cuts, sampling and
seeds come from the experiment code in src/handoff; this file only shows the process.

    python live_handoff.py                  # LogiQA 441, Qwen3-1.7B -> Qwen3-4B, 512-token draft
    python live_handoff.py --item 7303 --cap 256
"""
import argparse, datetime, gc, json, os, re, shutil, subprocess, sys, textwrap, threading, time, types
from pathlib import Path

sys.dont_write_bytecode = True
os.environ.setdefault("HF_HUB_OFFLINE", "1")  # models are already cached; never wait on the network
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
HERE = Path(__file__).resolve().parent
REPO = HERE.parent
DATA = Path(os.environ.get("HANDOFF_LOGIQA", REPO / "data" / "pilot_logiqa_100.jsonl"))
CONFIG = REPO / "configs" / "pilot_qwen3_4b_8b_v2_fg.json"
sys.path[:0] = [str(REPO / "src"), str(REPO / "experiments" / "logiqa_option_coverage")]
if os.name == "nt":  # the runner locks run folders with fcntl; the demo never opens a run folder
    sys.modules.setdefault("fcntl", types.ModuleType("fcntl"))

C = dict(dim="\033[38;2;165;165;165m", blue="\033[96m", green="\033[92m", yellow="\033[93m", red="\033[91m", bold="\033[1m", off="\033[0m")
NAMES = {"qwen3_1_7b": "Qwen3-1.7B", "qwen3_4b": "Qwen3-4B", "qwen3_8b": "Qwen3-8B"}


class Log:
    """Every row goes to the terminal in colour and to a plain-text file."""

    def __init__(self, path):
        self.file = open(path, "w", encoding="utf-8")
        self.width = max(80, min(shutil.get_terminal_size((118, 30)).columns - 1, 130))
        self.open_row = False

    def raw(self, text, color="off"):
        print(C[color] + text + C["off"], end="", flush=True)
        self.file.write(text)
        self.file.flush()

    def head(self, tag, color):
        self.raw(datetime.datetime.now().strftime("%H:%M:%S "), "dim")
        self.raw(f"[{tag:<5}] ", color)

    def row(self, tag, text, color="off", tag_color="dim"):
        self.close_row()
        for i, part in enumerate(textwrap.wrap(text, self.width - 17) or [""]):
            self.head(tag, tag_color) if i == 0 else self.raw(" " * 17)
            self.raw(part, color)
            self.raw("\n")

    def step(self, title):
        self.close_row()
        self.raw("\n" + f"--- {title} ".ljust(self.width, "-") + "\n", "bold")

    def close_row(self):
        if self.open_row:
            self.raw("\n")
            self.open_row = False


class Gpu(threading.Thread):
    """Keeps the latest nvidia-smi reading; one process polls once a second."""

    def __init__(self):
        super().__init__(daemon=True)
        self.now = None
        fields = "utilization.gpu,memory.used,memory.total,power.draw,temperature.gpu"
        try:
            self.process = subprocess.Popen(["nvidia-smi", "-i", "0", f"--query-gpu={fields}", "--format=csv,noheader,nounits", "-lms", "1000"],
                                            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
        except OSError:
            self.process = None

    def run(self):
        for line in self.process.stdout if self.process else ():
            part = [x.strip() for x in line.split(",")]
            if len(part) == 5:
                self.now = part

    def text(self):
        if not self.now:
            return None
        use, used, total, watt, heat = self.now
        return f"GPU {use}% | {float(used) / 1024:.1f}/{float(total) / 1024:.1f} GB | {watt} W | {heat} C"

    def stop(self):
        if self.process:
            self.process.terminate()


class Live:
    """Transformers streamer: writes tokens into numbered log rows as they are generated."""

    def __init__(self, log, gpu, tokenizer, tag, color, question, draft, discussed):
        self.log, self.gpu, self.tokenizer, self.tag, self.color = log, gpu, tokenizer, tag, color
        self.question, self.draft, self.discussed = question, draft, discussed
        self.seen = discussed(draft, question) if draft else set()
        self.prompt, self.cache, self.shown, self.word, self.text = True, [], 0, "", ""
        self.count = self.column = 0
        self.started = self.reported = None

    def put(self, value):
        if self.prompt:  # the first call carries the prompt
            self.prompt = False
            return
        if self.started is None:
            self.started = self.reported = time.perf_counter()
        ids = value.reshape(-1).tolist()
        self.count += len(ids)
        self.cache += ids
        text = self.tokenizer.decode(self.cache, skip_special_tokens=False)
        if text.endswith("\ufffd"):
            return
        new, self.shown = text[self.shown:], len(text)
        if text.endswith("\n"):
            self.cache, self.shown = [], 0
        self.text += new
        self.word += new
        while match := re.match(r"(\S*)(\s+)", self.word):
            self.word = self.word[match.end():]
            self.write(match.group(1), "\n" in match.group(2))

    def write(self, word, line_end):
        if word:
            if self.log.open_row and self.column + len(word) >= self.log.width:
                self.end_row()
            if not self.log.open_row:
                self.log.head(self.tag, self.color)
                self.log.raw(f"{self.count:>5} | ", "dim")
                self.log.open_row, self.column = True, 25
            self.log.raw(word + " ", self.color)
            self.column += len(word) + 1
        if line_end and self.log.open_row:
            self.end_row()

    def end_row(self):
        self.log.close_row()
        # Judge options only on finished sentences, so half a phrase never counts.
        ends = [m.end() for m in re.finditer(r"\n|[.!?](?=\s)", self.text)]
        if ends:
            new = self.discussed(self.draft + self.text[:ends[-1]], self.question) - self.seen
            if new:
                self.seen |= new
                self.log.row("opt", f"now discussing {', '.join(sorted(new))}     {chips(self.seen)}", "yellow", "yellow")
        now = time.perf_counter()
        if now - self.reported > 4:
            self.reported = now
            speed = f"{self.count / (now - self.started):.0f} tok/s"
            self.log.row("gpu", " | ".join(x for x in (self.gpu.text(), speed) if x), "dim")

    def end(self):
        if self.word:
            self.write(self.word, True)
            self.word = ""
        self.log.close_row()


def chips(seen):
    return "  ".join(f"{x}:{'done' if x in seen else '----'}" for x in "ABCD")


def memory_needed(spec):
    return spec.parameters * 2 / 2**30 + 0.7  # 16-bit weights plus room for the text, in GB


def stream_into(model, streamer):
    """Run the experiment's own generate() while a streamer listens."""
    original = model.model.generate

    class Scope:
        def __enter__(self):
            model.model.generate = lambda **kwargs: original(**kwargs, streamer=streamer)

        def __exit__(self, *_):
            del model.model.generate

    return Scope()


def main():
    parser = argparse.ArgumentParser(description="Reasoning handoff live demo")
    parser.add_argument("--item", default="441", help="LogiQA dev id in our 100-question set")
    parser.add_argument("--cap", type=int, default=512, help="token cap for the draft")
    parser.add_argument("--provider", default="qwen3_1_7b", choices=NAMES)
    parser.add_argument("--receiver", default="qwen3_4b", choices=NAMES)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--max-added", type=int, default=3000, help="stop the continuation after this many tokens")
    args = parser.parse_args()
    if args.cap < 1 or args.max_added < 1:
        parser.error("--cap and --max-added must be positive")

    if not DATA.is_file():
        sys.exit(f"LogiQA questions not found: {DATA}\nSee demo/README.md for the command that prepares them.")
    items = {r["id"].split("/")[-1]: r for r in map(json.loads, open(DATA, encoding="utf-8"))}
    if args.item not in items:
        parser.error(f"unknown item {args.item}. Try one of: {', '.join(list(items)[:12])} ...")
    item, config = items[args.item], json.loads(CONFIG.read_text(encoding="utf-8"))

    os.system("")  # switches on ANSI colours in older Windows consoles
    (HERE / "logs").mkdir(exist_ok=True)
    stem = HERE / "logs" / f"{datetime.datetime.now():%Y%m%d_%H%M%S}_{args.item}_{args.cap}"
    log = Log(str(stem) + ".log")
    source, target = NAMES[args.provider], NAMES[args.receiver]
    log.raw("=" * log.width + "\n", "bold")
    log.raw(f" REASONING HANDOFF, LIVE    {source} drafts -> {target} answers    LogiQA {args.item}    {args.cap}-token draft\n", "bold")
    log.raw("=" * log.width + "\n", "bold")
    log.row("env", "loading PyTorch ...")

    import torch
    import transformers
    from transformers.utils import logging as hf_logging
    hf_logging.set_verbosity_error()
    hf_logging.disable_progress_bar()
    import handoff
    from common import options_discussed
    from handoff.backend import TransformersBackend
    from handoff.core import MODELS, cut_trace, extract_answer, make_free_generation_prompt, make_prompt, parse_continuation, parse_trace, question_prompt
    from handoff.runner import FG_ANSWER_TOKENS, Store, case_seed, free_generation_budget, warm_backend

    if not torch.cuda.is_available():
        sys.exit("No CUDA GPU found.")
    total = torch.cuda.mem_get_info(0)[1] / 2**30
    for key in (args.provider, args.receiver):
        if memory_needed(MODELS[key]) > total:
            sys.exit(f"{NAMES[key]} needs about {memory_needed(MODELS[key]):.0f} GB of GPU memory. This GPU has {total:.0f} GB.")
    log.row("env", f"{torch.cuda.get_device_name(0)} | torch {torch.__version__} | transformers {transformers.__version__} | {config['dtype']} | seed {args.seed}")
    log.row("code", f"prompts, cut and generation from {Path(handoff.__file__).parent.relative_to(HERE.parent).as_posix()}")
    log.row("data", f"{item['id']} | four options | answer key hidden until the end")
    for line in item["question"].split("\n"):
        for part in textwrap.wrap(line, log.width - 19):
            log.raw(" " * 17 + part + "\n")

    gpu = Gpu()
    gpu.start()
    question = question_prompt(item, config["prompt_version"])
    answer_options = lambda thinking: Store.answer_kwargs(types.SimpleNamespace(config=config), item, thinking)
    record = dict(item=item["id"], provider=args.provider, receiver=args.receiver, cap=args.cap, seed=args.seed,
                  gpu=torch.cuda.get_device_name(0), torch=torch.__version__, transformers=transformers.__version__)
    model = None

    def load(key):
        need, free = memory_needed(MODELS[key]), torch.cuda.mem_get_info(0)[0] / 2**30
        log.row("load", f"{NAMES[key]} -> GPU  (needs about {need:.1f} GB, {free:.1f} GB free)")
        if free < need:
            log.row("warn", "not enough free GPU memory: close other apps, or this will be slow", "red", "red")
        started = time.perf_counter()
        loaded = TransformersBackend(MODELS[key], "cuda:0", config["dtype"])
        warm_backend(loaded, key, config)
        log.row("load", f"{NAMES[key]} ready in {time.perf_counter() - started:.1f} s, {torch.cuda.memory_allocated(0) / 2**30:.1f} GB on the GPU")
        return loaded

    try:
        # 1. the provider drafts under a token cap
        log.step(f"STEP 1   {source} starts solving, at most {args.cap} tokens")
        model = load(args.provider)
        prompt = make_prompt(model.tokenizer, MODELS[args.provider], question, True)
        live = Live(log, gpu, model.tokenizer, "draft", "blue", item["question"], "", options_discussed)
        with stream_into(model, live):
            draft = model.generate(prompt, args.cap, case_seed(args.seed, item["id"], args.provider), config["sampling"]["on"], stop_think=True)
        trace = parse_trace(draft["ids"], model.tokenizer, MODELS[args.provider], prompt, allow_partial=True)
        prefix = cut_trace(trace["ids"], model.tokenizer, 1.0, "token")

        # 2. what did the draft leave undone?
        log.step("STEP 2   The draft is cut and handed over")
        finished, seen = trace["status"] == "complete", options_discussed(prefix["text"], item["question"])
        left = [x for x in "ABCD" if x not in seen]
        log.row("cut", f"{source} " + ("finished its reasoning" if finished else "hit the cap before finishing") + f": {draft['output_tokens']} tokens in {draft['generation_seconds']:.1f} s")
        log.row("opt", f"options in the draft     {chips(seen)}", "yellow", "yellow")
        keep = not finished and bool(left)
        why = "the draft is finished" if finished else f"option {', '.join(left)} not discussed" if left else "all four options discussed"
        log.row("rule", f"{why} -> {'KEEP REASONING' if keep else 'ANSWER NOW'}", "bold", "yellow")
        model.close()
        model = None
        gc.collect()
        torch.cuda.empty_cache()
        log.row("load", f"{source} removed from the GPU")
        model = load(args.receiver)
        spec, seed = MODELS[args.receiver], case_seed(args.seed, item["id"], args.receiver)

        # 3. same draft, answer at once
        log.step(f"STEP 3   Run A: {target} gets the draft and must answer now")
        prompt_now = make_prompt(model.tokenizer, spec, question, False, prefix["text"])
        live = Live(log, gpu, model.tokenizer, "now", "green", item["question"], prefix["text"], options_discussed)
        with stream_into(model, live):
            now = model.generate(prompt_now, config["receiver_max_new_tokens"], seed, config["sampling"]["off"], **answer_options(False))
        answer_now = extract_answer(now["text"])
        log.row("done", f"answer {answer_now} after {now['output_tokens']} new tokens, {now['generation_seconds']:.1f} s")

        # 4. same draft, keep reasoning
        log.step(f"STEP 4   Run B: {target} gets the same draft and may keep reasoning")
        prompt_more = make_free_generation_prompt(model.tokenizer, spec, question, prefix["text"])
        budget = free_generation_budget(model, spec, prompt_more, min(args.max_added, config["provider_max_new_tokens"]))
        options = answer_options(True)
        options.pop("fit_context", None)
        options["thinking_budget"] = budget["effective_thought_tokens"]
        log.row("draft", "... " + " ".join(prefix["text"].split())[-(log.width - 25):].partition(" ")[2], "blue", "blue")
        live = Live(log, gpu, model.tokenizer, "more", "green", item["question"], prefix["text"], options_discussed)
        with stream_into(model, live):
            more = model.generate(prompt_more, budget["effective_thought_tokens"] + budget["closing_tokens"] + FG_ANSWER_TOKENS, seed, config["sampling"]["on"], **options)
        added = parse_continuation(more["ids"], model.tokenizer, spec)
        answer_more, forced = extract_answer(added["answer_text"]), more["bounded_thinking"]["forced_close"]
        log.row("done", f"answer {answer_more} after {more['output_tokens']} new tokens, {more['generation_seconds']:.1f} s" + (f" (stopped by the demo limit of {args.max_added} tokens)" if forced else ""))

        # 5. compare with the key
        key = item["answer"]
        log.step(f"RESULT   answer key: {key}")
        for name, answer, out, pick in (("A  answer now", answer_now, now, not keep), ("B  keep reasoning", answer_more, more, keep)):
            good = answer == key
            log.raw(f"   {name:<20}{answer or '-'}  {'CORRECT' if good else 'WRONG':<9}{draft['output_tokens']:>5} draft + {out['output_tokens']:>5} new tokens"
                    f"{out['generation_seconds']:>8.1f} s{'    <- our rule picks this' if pick else ''}\n", "green" if good else "red")
        log.raw("\n   One question, one seed. It shows the process, not the accuracy.\n", "dim")
        record.update(gold=key, draft=dict(ids=draft["ids"], text=prefix["text"], tokens=draft["output_tokens"], seconds=draft["generation_seconds"], finished=finished),
                      options_discussed=sorted(seen), rule="keep_reasoning" if keep else "answer_now",
                      answer_now=dict(answer=answer_now, ids=now["ids"], tokens=now["output_tokens"], seconds=now["generation_seconds"]),
                      keep_reasoning=dict(answer=answer_more, ids=more["ids"], text=added["text"], tokens=more["output_tokens"], seconds=more["generation_seconds"], forced_close=forced))
        Path(str(stem) + ".json").write_text(json.dumps(record, ensure_ascii=False, indent=1), encoding="utf-8")
        log.raw(f"   Saved: {stem.relative_to(HERE.parent).as_posix()}.log and .json\n", "dim")
    except KeyboardInterrupt:
        log.row("stop", "stopped by the user", "red", "red")
    finally:
        gpu.stop()
        if model is not None:
            model.close()
        log.file.close()


if __name__ == "__main__":
    main()
