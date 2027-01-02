# ⚖️ AIME online control: the receiver's own reasoning at the same cap

> **Team 12 (Quokka) · SWE3028 Capstone Design, Sungkyunkwan University, Fall 2026**
> Bidirectional reasoning handoff between Qwen3-4B and Qwen3-8B. Start with the [project overview on `main`](https://github.com/jaeiko/reasoning-handoff/tree/main) for the research questions, the full results and the map of all branches.

This branch adds the **"own trace" control** for the online AIME runs. It is the source of the "own trace" numbers on slides 10 and 12, for example 8B → 4B: **17/30 with the 8B draft vs 14/30 with 4B's own reasoning**.

## Why this control

In the handoff run, the receiver reads the **other** model's reasoning, cut at a token cap, followed by our advisor's sentence and `</think>`. The original online control closed the receiver's own reasoning with `</think>` only, so the two runs differed in the closing prompt as well as in whose reasoning was read.

Here the receiver reads **its own** online reasoning, cut at the same cap (and, for screened runs, just before its own first answer), followed by exactly the same sentence and closing tag. Only the answer is generated again, so the only difference from the handoff is whose reasoning was passed.

## 📊 Results (finished December 9)

AIME 2025, 30 problems, seed 17, drafts cut before the correct answer first appears. The receiver gets the reasoning up to the token cap, then the advisor's sentence and `</think>`, and answers at once. Time is one clock from the start of the provider to the receiver's answer; tokens are those both models generated.

| Cap | 4B draft → 8B | 8B own draft → 8B | 8B draft → 4B | 4B own draft → 4B |
|---|---|---|---|---|
| 8,192 | 9/30 · 246 s | 9/30 · 279 s | 11/30 · 279 s | 10/30 · 245 s |
| 16,384 | 12/30 · 382 s | 12/30 · 429 s | 15/30 · 428 s | 13/30 · 381 s |
| 36,864 | 13/30 · 507 s | 15/30 · 559 s | **17/30** · 558 s | 14/30 · 506 s |
| Receiver alone, thinking on | 8B 23/30 · 671 s | | 4B 21/30 · 603 s | |
| Receiver alone, thinking off | 8B 0/30 | | 4B 0/30 | |

- **8B → 4B:** the 8B draft beats the 4B's own draft at every cap (+1, +2, +3). At 36,864 the paired test gives p = 0.45 on 30 problems, so this is a trend.
- **4B → 8B:** the 4B draft is as good as the 8B's own at the two lower caps and 2 below at 36,864, and it is a little faster because the 4B writes the draft.
- No condition reaches the receiver alone with thinking on.

## 🗂 What is here

| Path | What it does |
|---|---|
| [`experiments/school_gpu_20261129/continuous_time/online_self_cap.py`](experiments/school_gpu_20261129/continuous_time/online_self_cap.py) | The control: builds every job, runs it, and writes the paired table |
| [`tests/test_school_online_self_cap.py`](tests/test_school_online_self_cap.py) | Checks the prompts and the pairing |

The rest of the branch is the school GPU study code of [`claude/project-thread-hbytot`](https://github.com/jaeiko/reasoning-handoff/tree/claude/project-thread-hbytot) as of December 5.

## 🚀 Run it

```bash
cd experiments/school_gpu_20261129/continuous_time
python online_self_cap.py check  --root <saved one-clock AIME run> --out <output folder>   # CPU only
python online_self_cap.py run    --root <saved one-clock AIME run> --out <output folder>   # GPU
python online_self_cap.py report --root <saved one-clock AIME run> --out <output folder>   # CPU only
```

- `check` rebuilds every receiver prompt with the pinned tokenizers and verifies the sentence and closing tag.
- `run` refuses to start while another process is using a GPU. Add `--limit N` to run only the first N jobs.
- Time is the receiver's own provider time at the cap plus the answer time, the same split as the handoff.
- It reads the saved one-clock AIME measurements and never changes existing records.

## 🌿 Other branches

| Branch | Purpose |
|---|---|
| [`main`](https://github.com/jaeiko/reasoning-handoff/tree/main) | Project overview, shared CLI, pilot protocol |
| [`claude/project-thread-d6tygy`](https://github.com/jaeiko/reasoning-handoff/tree/claude/project-thread-d6tygy) | Latest school GPU code: the study and everything after it (ten steps, self-handoff control, GPQA-Diamond) |
| [`claude/project-thread-hbytot`](https://github.com/jaeiko/reasoning-handoff/tree/claude/project-thread-hbytot) | School GPU study for AIME 2025 and MMLU-Pro, without the December 27 – January 2 additions |
| [`experiment/online-same-cap-control`](https://github.com/jaeiko/reasoning-handoff/tree/experiment/online-same-cap-control) | AIME online own-trace control |
| [`experiment/aime-review-continuation`](https://github.com/jaeiko/reasoning-handoff/tree/experiment/aime-review-continuation) | Follow-up: the receiver checks the draft before continuing |
| [`feat/logiqa-online-continuation`](https://github.com/jaeiko/reasoning-handoff/tree/feat/logiqa-online-continuation) | Complete LogiQA code: pipeline, online keep-reasoning, slide-number scripts and the two demo programs |
| [`feat/offline-exposure-judgment`](https://github.com/jaeiko/reasoning-handoff/tree/feat/offline-exposure-judgment) | Base LogiQA pipeline and answer-exposure judgment |
| [`feat/ten-step-handoff`](https://github.com/jaeiko/reasoning-handoff/tree/feat/ten-step-handoff) | Offline ten-step handoff for LogiQA and ZebraLogic |
| [`experiment/colab-a100-4b-8b`](https://github.com/jaeiko/reasoning-handoff/tree/experiment/colab-a100-4b-8b) | LogiQA pilot on a Colab A100 |

Working notes in `docs/` and some code comments are in Korean. The [original Korean project guide](https://github.com/jaeiko/reasoning-handoff/blob/f8515781ae26f9381f8332580398f9ba7c9e3016/README.md) keeps the earlier commands and settings.
