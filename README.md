# 🔟 Ten-step handoff: LogiQA and ZebraLogic

> **Team 12 (Quokka) · SWE3028 Capstone Design, Sungkyunkwan University, Fall 2026**
> Bidirectional reasoning handoff between Qwen3-4B and Qwen3-8B. Start with the [project overview on `main`](https://github.com/jaeiko/reasoning-handoff/tree/main) for the research questions, the full results and the map of all branches.

This branch adds an **offline ten-step handoff** on top of the LogiQA pipeline of [`feat/offline-exposure-judgment`](https://github.com/jaeiko/reasoning-handoff/tree/feat/offline-exposure-judgment). It is a **follow-up in progress** and is not part of the final presentation's results.


> **Status (January 2, 2027):** code only. No results of this LogiQA/ZebraLogic ten-step run are saved in the repository. A separate ten-step handoff on AIME 2025, MMLU-Pro and GPQA-Diamond ran on the school GPUs; its code and results are on [`claude/project-thread-d6tygy`](https://github.com/jaeiko/reasoning-handoff/tree/claude/project-thread-d6tygy) and [`main`](https://github.com/jaeiko/reasoning-handoff/tree/main#-after-the-presentation-december-13--january-2).

## The idea

Instead of cutting at a token count or a share of the trace, the provider is asked to write its reasoning as exactly ten marked steps (`Step N:` … `[END STEP N]`). We cut after step 1, 2, … 10 and pass that to the receiver, which either answers right away or keeps reasoning.

| Condition | Provider → receiver | Steps | Receiver |
|---|---|---|---|
| `handoff` | Other model | 1–10 | Answers right away |
| `self` | Same model | 5 | Answers right away |
| `handoff_fg` | Other model | 1–10 | Keeps reasoning |
| `self_fg` | Same model | 5 | Keeps reasoning |

Baselines are each model alone with thinking on and off. Comparing the ten-step run with the normal solo run shows whether the step instruction itself changed accuracy. Drafts that never reach a step are recorded as `step_unavailable`, not dropped.

## Scale

100 questions per dataset, one seed: 600 solo runs, 2,200 runs answering right away and 2,200 keep-reasoning runs, **5,000 in total** per dataset.

## 🗂 What is here

| Path | What it does |
|---|---|
| [`experiments/ten_step_offline/`](experiments/ten_step_offline) | The ten-step study: step parsing, cuts, runs, summary ([details, Korean](experiments/ten_step_offline/README.md)) |
| [`experiments/ten_step_offline/config_qwen3_4b_8b.json`](experiments/ten_step_offline/config_qwen3_4b_8b.json) | Same models, seed and sampling as the LogiQA pipeline, prompt version 3 |
| [`tests/test_ten_step_offline.py`](tests/test_ten_step_offline.py) | Tests for step markers and cuts |
| [`scripts/run_logiqa_pipeline.sh`](scripts/run_logiqa_pipeline.sh) | The regular LogiQA pipeline, unchanged |

## 🚀 Run it

```bash
git clone -b feat/ten-step-handoff https://github.com/jaeiko/reasoning-handoff.git
cd reasoning-handoff
bash experiments/ten_step_offline/run.sh logiqa 100
bash experiments/ten_step_offline/run.sh zebralogic 100
```

With two GPUs, set `CUDA_VISIBLE_DEVICES=0` and `1` to run both datasets at once. Results go to `runs/<label>/`, with `audit.json` and `summary.json`. Do not mix these numbers with the prompt-version-2 LogiQA runs.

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
