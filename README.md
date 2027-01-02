# 🧠 LogiQA pipeline: answer right away or keep reasoning?

> **Team 12 (Quokka) · SWE3028 Capstone Design, Sungkyunkwan University, Fall 2026**
> Bidirectional reasoning handoff between Qwen3-4B and Qwen3-8B. Start with the [project overview on `main`](https://github.com/jaeiko/reasoning-handoff/tree/main) for the research questions, the full results and the map of all branches.

This branch is [`feat/offline-exposure-judgment`](https://github.com/jaeiko/reasoning-handoff/tree/feat/offline-exposure-judgment) plus the three parts that were still missing: the **online keep-reasoning stage** (`online_fg`), the **analysis scripts** for the slide numbers and the **demo programs**. Together they are the LogiQA code behind slides 13–20 of the final presentation. The same receiver gets the same draft twice: once it must **answer right away**, once it may **keep reasoning**. The branch also flags drafts that may already reveal the answer, so they can be judged offline.


> **Status (January 2, 2027):** finished. These are the LogiQA results of the final presentation (slides 13–20). Next steps proposed there (fix the keep-reasoning rule first, then test it on new questions, more seeds and another model pair) have not been run.

## 📊 Results (100 questions, both directions, seed 17, NVIDIA A100)

| Finding | Numbers |
|---|---|
| The provider hit the 512-token cap, and the receiver kept writing | 147 of 147 |
| The provider had closed its reasoning, and the receiver kept writing | 0 of 52 |
| Accuracy, answer right away → keep reasoning, **options left** | 72% → **81%** (710 pairs) |
| Accuracy, answer right away → keep reasoning, **all four covered** | 73% → 71% (392 pairs) |
| Wrong finished drafts that the receiver corrected | 0 of 41 |
| Rule "keep reasoning only when options are left", 597 online handoffs | 472 correct, same as always continuing, 9.5% fewer tokens |

One seed, one model pair, 100 questions, and the rule was found in this same data. The demo clips on slides 15 and 18 were made with [`demo/`](demo/README.md). The local Qwen3-1.7B/4B setup for an RTX 5070 is on [`experiment/colab-a100-4b-8b`](https://github.com/jaeiko/reasoning-handoff/tree/experiment/colab-a100-4b-8b).

## ⚙️ Setup

| Item | Value |
|---|---|
| Config | Online: [`configs/pilot_qwen3_4b_8b_v2_fg.json`](configs/pilot_qwen3_4b_8b_v2_fg.json). Offline: [`configs/pilot_qwen3_4b_8b_v2_fg_record.json`](configs/pilot_qwen3_4b_8b_v2_fg_record.json), the same settings, but a failed provider run is recorded instead of stopping the study |
| Models | Qwen3-4B and Qwen3-8B, bfloat16 |
| Online caps | 256 · 512 · 1,024 provider tokens, both directions |
| Offline cuts | 25 · 50 · 75 · 100% of the finished trace |
| Receiver | `handoff`, `online_handoff`: answers right away. `handoff_fg`, `online_handoff_fg`: keeps reasoning in the open thinking block and closes it itself |
| Limits | Provider 32,768 tokens, receiver 2,048 tokens |

## 🗂 What is here

| Path | What it does |
|---|---|
| [`scripts/run_logiqa_pipeline.sh`](scripts/run_logiqa_pipeline.sh) | Whole pipeline: fixed questions → solo → handoff → handoff_fg → online → audit, summary, exposure candidates |
| [`src/handoff/runner.py`](src/handoff/runner.py) | Offline and online handoffs, answer right away and keep reasoning |
| [`experiments/logiqa_option_coverage/`](experiments/logiqa_option_coverage/README.md) | Recomputes the numbers on slides 13, 16, 17, 19 and 20, and the ten-step numbers in the paper, from the saved records |
| [`scripts/claude_mark_traces.py`](scripts/claude_mark_traces.py), [`scripts/codex_mark_traces.py`](scripts/codex_mark_traces.py) | Label which lines of a solution already point to an option ([details](experiments/logiqa_option_coverage/README.md#line-by-line-judgments)) |
| [`demo/`](demo/README.md) | Live one-question demo and fast replay of the 600 saved handoffs |
| [`src/handoff/judgment.py`](src/handoff/judgment.py) | Exports exposure candidates and computes accuracy after judging |
| [`scripts/vast_*.sh`](scripts) | Setup, run, status and result packing on rented Vast.ai GPUs |
| [`tests/test_online_fg_stage.py`](tests/test_online_fg_stage.py), [`tests/test_receiver_free_generation.py`](tests/test_receiver_free_generation.py), [`tests/test_offline_judgment.py`](tests/test_offline_judgment.py) | Tests for keep reasoning and exposure judgment |

## 🚀 Run it

```bash
git clone -b feat/logiqa-online-continuation https://github.com/jaeiko/reasoning-handoff.git
cd reasoning-handoff
bash scripts/run_logiqa_pipeline.sh configs/pilot_qwen3_4b_8b_v2_fg.json logiqa100 100           # everything
bash scripts/run_logiqa_pipeline.sh configs/pilot_qwen3_4b_8b_v2_fg.json logiqa100 100 offline   # or one part per GPU
bash scripts/run_logiqa_pipeline.sh configs/pilot_qwen3_4b_8b_v2_fg.json logiqa100 100 online
```

The pipeline script does not include the online keep-reasoning stage. Run it into its own folder, one direction per folder:

```bash
python -m handoff.cli run --config configs/pilot_qwen3_4b_8b_v2_fg.json --data data/pilot_logiqa_100.jsonl \
  --output runs/logiqa100_onlinefg_a --stage online_fg --provider qwen3_4b --receiver qwen3_8b   # 4B → 8B
python -m handoff.cli run --config configs/pilot_qwen3_4b_8b_v2_fg.json --data data/pilot_logiqa_100.jsonl \
  --output runs/logiqa100_onlinefg_b --stage online_fg --provider qwen3_8b --receiver qwen3_4b   # 8B → 4B
```

Running again with the same label skips saved records. A new machine needs a new label. For rented GPUs, follow the [Vast.ai guide](docs/vast-ai.md).

**Judging answer exposure.** The GPU run only flags candidates. Judging happens offline:

```bash
python -m handoff.cli export-candidates RUN_DIR       # -> RUN_DIR/exposure_candidates.jsonl
# fill in "judgment": exposed | not_exposed | ambiguous
python -m handoff.cli conditional-accuracy RUN_DIR --judgments judged.jsonl
```

Details: [docs/offline-exposure-judgment.md](docs/offline-exposure-judgment.md).

## 🌿 Other branches

| Branch | Purpose |
|---|---|
| [`main`](https://github.com/jaeiko/reasoning-handoff/tree/main) | Project overview, shared CLI, pilot protocol |
| [`claude/project-thread-d6tygy`](https://github.com/jaeiko/reasoning-handoff/tree/claude/project-thread-d6tygy) | Latest school GPU code: the study and everything after it (ten steps, self-handoff control, GPQA-Diamond) |
| [`claude/project-thread-hbytot`](https://github.com/jaeiko/reasoning-handoff/tree/claude/project-thread-hbytot) | School GPU study for AIME 2025 and MMLU-Pro, without the December 27 – January 2 additions |
| [`experiment/online-same-cap-control`](https://github.com/jaeiko/reasoning-handoff/tree/experiment/online-same-cap-control) | AIME online own-trace control |
| [`experiment/aime-review-continuation`](https://github.com/jaeiko/reasoning-handoff/tree/experiment/aime-review-continuation) | Follow-up: the receiver checks the draft before continuing |
| [`feat/offline-exposure-judgment`](https://github.com/jaeiko/reasoning-handoff/tree/feat/offline-exposure-judgment) | LogiQA pipeline and answer-exposure judgment, without the online keep-reasoning stage |
| [`feat/ten-step-handoff`](https://github.com/jaeiko/reasoning-handoff/tree/feat/ten-step-handoff) | Offline ten-step handoff for LogiQA and ZebraLogic |
| [`experiment/colab-a100-4b-8b`](https://github.com/jaeiko/reasoning-handoff/tree/experiment/colab-a100-4b-8b) | LogiQA pilot on a Colab A100 |

Working notes in `docs/` and some code comments are in Korean. The [original Korean project guide](https://github.com/jaeiko/reasoning-handoff/blob/f8515781ae26f9381f8332580398f9ba7c9e3016/README.md) keeps the earlier commands and settings.
