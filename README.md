# 🏫 School GPU study: AIME 2025 and MMLU-Pro

> **Team 12 (Quokka) · SWE3028 Capstone Design, Sungkyunkwan University, Fall 2026**
> Bidirectional reasoning handoff between Qwen3-4B and Qwen3-8B. Start with the [project overview on `main`](https://github.com/jaeiko/reasoning-handoff/tree/main) for the research questions, the full results and the map of all branches.

This branch holds the code behind the **AIME 2025 and MMLU-Pro results** of the final presentation (slides 6–12). Both directions, 4B → 8B and 8B → 4B, ran on the school GPUs with seed 17.

> **Since the presentation.** This branch also holds the runs of December 13 – January 2 (review cue, ten-step handoff, self-handoff control, GPQA-Diamond, small receivers) in [`experiments/school_gpu_20261129/review-1213/`](experiments/school_gpu_20261129/review-1213). Start with its [README](experiments/school_gpu_20261129/review-1213/README.md). Results and the current GPU queue are on [`main`](https://github.com/jaeiko/reasoning-handoff/tree/main#-after-the-presentation-december-13--january-2). Do not edit the `.py` or `.sh` files there: the school server checks their SHA-256.

| Dataset | Questions | Online token caps | Offline cuts |
|---|---|---|---|
| AIME 2025 | All 30 test problems | 8,192 · 16,384 · 36,864 | 25 · 50 · 75 · 100% |
| MMLU-Pro | All 70 validation questions, 14 categories | 256 · 512 · 1,024 | 25 · 50 · 75 · 100% |

## 📊 Results from this branch

All drafts are cut before the correct answer first appears. The receiver answers right away. Time and tokens are end to end and compared with the receiver alone.

| Setting | Correct answers | Time | Tokens |
|---|---|---:|---:|
| MMLU-Pro, 4B → 8B, offline 75% | 51/70 vs 52 (8B alone) | −29%\* | −24% |
| MMLU-Pro, 4B → 8B, online 1,024 | 48/70 vs 52 (8B alone) | −57% | −53% |
| AIME, 4B → 8B, online 36,864 | 13/30 vs 23 (8B alone) | −24.5% | −16.7% |
| AIME, 8B → 4B, online 36,864 | 17/30 vs 14 own trace, 21 alone | −7.5% | −17% |
| MMLU-Pro, 8B → 4B, offline 100% | 49/70 vs 47 own trace, 51 alone | −24% | −31% |

\*Estimated from per-question records.

**Timing example (slide 9).** AIME, 4B → 8B, last screened offline cut: 4B generated 12,620 tokens through the cut and 8B added 8.7, for **508.6 s** per problem. 8B alone took 672.8 s and 15,158 tokens.

## 🗂 What is here

| Path | What it does |
|---|---|
| [`scripts/run_fixed_cut_continuation.py`](scripts/run_fixed_cut_continuation.py) | Entry point: `prepare`, `canary`, `run` for fixed online caps and offline cuts |
| [`src/handoff/fixed_cuts/`](src/handoff/fixed_cuts) | Cutting, answer-exposure screening, timing and reports for the fixed-cut study |
| [`experiments/school_gpu_20261129/study.py`](experiments/school_gpu_20261129/study.py) | The school GPU queue: how the provider is cut and the receiver is called |
| [`experiments/school_gpu_20261129/measurement/`](experiments/school_gpu_20261129/measurement) | Rules that find the correct answer in a passed draft (exposure v7) |
| [`experiments/school_gpu_20261129/continuous_time/`](experiments/school_gpu_20261129/continuous_time) | One-clock timing from the start of the provider to the receiver's answer |
| [`experiments/school_gpu_20261129/boundary_report/`](experiments/school_gpu_20261129/boundary_report) | Read-only export of accuracy, time and tokens per handoff point |
| [`experiments/school_gpu_20261129/review-1213/`](experiments/school_gpu_20261129/review-1213) | Everything after the presentation: review cue, handoff audits, vLLM latency, ten-step handoff, self-handoff control, GPQA-Diamond, small receivers. See its [README](experiments/school_gpu_20261129/review-1213/README.md) |
| [`experiments/school_gpu_20261129/review-1209/`](experiments/school_gpu_20261129/review-1209), [`review-1211/`](experiments/school_gpu_20261129/review-1211) | Follow-up: the receiver is asked to check the draft before continuing |

The demo on slides 6–7 is a recording of the follow-up where the receiver keeps reasoning, run on the school GPUs on December 11.

## 🚀 Run it

On a Linux GPU machine with CUDA 12.8. `prepare` needs no GPU.

```bash
git clone --single-branch --branch claude/project-thread-d6tygy \
  https://github.com/jaeiko/reasoning-handoff.git school-handoff
cd school-handoff
python -m venv .venv && . .venv/bin/activate
python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -e '.[gpu-cu128]'
python scripts/run_fixed_cut_continuation.py prepare runs/lab-fixed-seed17
python scripts/run_fixed_cut_continuation.py canary  runs/lab-fixed-seed17
python scripts/run_fixed_cut_continuation.py run     runs/lab-fixed-seed17
```

- `prepare` downloads pinned versions of AIME 2025 and MMLU-Pro and checks them against the school's question files (question order seed 20261022, generation seed 17).
- `canary` checks both directions at seven handoff points on the first question of each dataset.
- By default 4B loads on the first GPU and 8B on the second. Add `--one-gpu` to use a single large GPU.
- Results: `report/paired-results.csv` has one row per question, direction and handoff point. `results/*.json.gz` holds the exact receiver input.

Full guide (Korean): [docs/fixed-cut-continuation.md](docs/fixed-cut-continuation.md) · [school GPU release notes](experiments/school_gpu_20261129/README.md).

## 🌿 Other branches

| Branch | Purpose |
|---|---|
| [`main`](https://github.com/jaeiko/reasoning-handoff/tree/main) | Project overview, shared CLI, pilot protocol |
| [`claude/project-thread-d6tygy`](https://github.com/jaeiko/reasoning-handoff/tree/claude/project-thread-d6tygy) | This branch: the school GPU study and everything after it |
| [`claude/project-thread-hbytot`](https://github.com/jaeiko/reasoning-handoff/tree/claude/project-thread-hbytot) | The same study without the December 27 – January 2 additions |
| [`experiment/online-same-cap-control`](https://github.com/jaeiko/reasoning-handoff/tree/experiment/online-same-cap-control) | AIME online own-trace control |
| [`experiment/aime-review-continuation`](https://github.com/jaeiko/reasoning-handoff/tree/experiment/aime-review-continuation) | Follow-up: the receiver checks the draft before continuing |
| [`feat/logiqa-online-continuation`](https://github.com/jaeiko/reasoning-handoff/tree/feat/logiqa-online-continuation) | Complete LogiQA code: pipeline, online keep-reasoning, slide-number scripts and the two demo programs |
| [`feat/offline-exposure-judgment`](https://github.com/jaeiko/reasoning-handoff/tree/feat/offline-exposure-judgment) | Base LogiQA pipeline and answer-exposure judgment |
| [`feat/ten-step-handoff`](https://github.com/jaeiko/reasoning-handoff/tree/feat/ten-step-handoff) | Offline ten-step handoff for LogiQA and ZebraLogic |
| [`experiment/colab-a100-4b-8b`](https://github.com/jaeiko/reasoning-handoff/tree/experiment/colab-a100-4b-8b) | LogiQA pilot on a Colab A100 |

Working notes in `docs/` and some code comments are in Korean. The [original Korean project guide](https://github.com/jaeiko/reasoning-handoff/blob/f8515781ae26f9381f8332580398f9ba7c9e3016/README.md) keeps the earlier commands and settings.
