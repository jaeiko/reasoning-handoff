# ☁️ LogiQA pilot on a Colab A100

> **Team 12 (Quokka) · SWE3028 Capstone Design, Sungkyunkwan University, Fall 2026**
> Bidirectional reasoning handoff between Qwen3-4B and Qwen3-8B. Start with the [project overview on `main`](https://github.com/jaeiko/reasoning-handoff/tree/main) for the research questions, the full results and the map of all branches.

This branch runs the **Qwen3-4B ↔ Qwen3-8B LogiQA pilot** from a single Colab notebook on an A100. It uses the same settings as the server pilot ([`configs/pilot_qwen3_4b_8b_v2.json`](configs/pilot_qwen3_4b_8b_v2.json)) and is an earlier, simpler setup of the LogiQA pipeline on [`feat/offline-exposure-judgment`](https://github.com/jaeiko/reasoning-handoff/tree/feat/offline-exposure-judgment).


> **Status (January 2, 2027):** finished pilot. The full 100-question LogiQA results on an A100 came from [`feat/logiqa-online-continuation`](https://github.com/jaeiko/reasoning-handoff/tree/feat/logiqa-online-continuation), whose README has the numbers. Keep this branch for the notebook and the single 12 GB GPU setup.

## 🚀 Run it

1. Open [`colab/a100_logiqa_qwen3_4b_8b.ipynb`](colab/a100_logiqa_qwen3_4b_8b.ipynb) in Google Colab.
2. Runtime → Change runtime type → **A100 GPU**, high RAM if available.
3. Run the cells from the top. The notebook:
   - checks the GPU and mounts Google Drive to save progress,
   - clones this branch,
   - creates its own virtual environment and runs `scripts/server_setup.sh`,
   - runs `scripts/run_logiqa_pipeline.sh`: fixed questions → solo → handoff → online in both directions → audit and summary,
   - copies `data/` and `runs/` to Drive every 10 minutes, so a new session can resume.

| Setting | Value |
|---|---|
| Questions | `N_ITEMS = 100` (10 matches the server pilot) |
| Models | Qwen3-4B and Qwen3-8B, both on one A100 |
| Online caps | 256 · 512 · 1,024 provider tokens |
| Offline cuts | 25 · 50 · 75 · 100% |
| Receiver | Answers right away (keep reasoning was added later on `feat/offline-exposure-judgment`) |
| Run time | A few hours for 100 questions, including about 24 GB of model downloads |

The notebook still asks for a `GITHUB_TOKEN` secret, from when the repository was private. Any GitHub token with read access works. `HF_TOKEN` is optional.

## 💻 Local run on one 12 GB GPU (RTX 5070)

The same branch runs the study on a single consumer GPU with the smaller pair **Qwen3-1.7B → Qwen3-4B**, one model resident at a time. The local demo on slide 15 uses the same pair on this card. Timing on this card is for reference only.

```powershell
$env:PYTHONUTF8='1'
.venv\Scripts\python.exe -m handoff.finishable_study prepare-local runs/<name> --inputs runs/finishable_inputs --config configs/finishable_local_1_7b_4b.json
.venv\Scripts\python.exe -m handoff.finishable_study run runs/<name>
```

Config: [`configs/finishable_local_1_7b_4b.json`](configs/finishable_local_1_7b_4b.json). Details (Korean): [docs/finishable-free-generation.md](docs/finishable-free-generation.md). The demo programs of slides 15 and 18 are on [`feat/logiqa-online-continuation`](https://github.com/jaeiko/reasoning-handoff/tree/feat/logiqa-online-continuation).

## 🗂 What is here

| Path | What it does |
|---|---|
| [`colab/a100_logiqa_qwen3_4b_8b.ipynb`](colab/a100_logiqa_qwen3_4b_8b.ipynb) | The notebook |
| [`scripts/run_logiqa_pipeline.sh`](scripts/run_logiqa_pipeline.sh) | The pipeline it calls |
| [`src/handoff/runner.py`](src/handoff/runner.py) | Online handoff with one model resident on a single GPU, and save points between conditions |

## 🌿 Other branches

| Branch | Purpose |
|---|---|
| [`main`](https://github.com/jaeiko/reasoning-handoff/tree/main) | Project overview, shared CLI, pilot protocol |
| [`claude/project-thread-d6tygy`](https://github.com/jaeiko/reasoning-handoff/tree/claude/project-thread-d6tygy) | Latest school GPU code: the study and everything after it (ten steps, self-handoff control, GPQA-Diamond) |
| [`claude/project-thread-hbytot`](https://github.com/jaeiko/reasoning-handoff/tree/claude/project-thread-hbytot) | School GPU study for AIME 2025 and MMLU-Pro, without the December 27 – January 2 additions |
| [`experiment/online-same-cap-control`](https://github.com/jaeiko/reasoning-handoff/tree/experiment/online-same-cap-control) | AIME online own-trace control |
| [`experiment/aime-review-continuation`](https://github.com/jaeiko/reasoning-handoff/tree/experiment/aime-review-continuation) | Follow-up: the receiver checks the draft before continuing |
| [`feat/logiqa-online-continuation`](https://github.com/jaeiko/reasoning-handoff/tree/feat/logiqa-online-continuation) | Complete LogiQA code: online keep reasoning, slide numbers, demo |
| [`feat/offline-exposure-judgment`](https://github.com/jaeiko/reasoning-handoff/tree/feat/offline-exposure-judgment) | LogiQA pipeline and answer-exposure judgment |
| [`feat/ten-step-handoff`](https://github.com/jaeiko/reasoning-handoff/tree/feat/ten-step-handoff) | Offline ten-step handoff for LogiQA and ZebraLogic |
| [`experiment/colab-a100-4b-8b`](https://github.com/jaeiko/reasoning-handoff/tree/experiment/colab-a100-4b-8b) | LogiQA pilot on a Colab A100 |

Working notes in `docs/` and some code comments are in Korean. The [original Korean project guide](https://github.com/jaeiko/reasoning-handoff/blob/f8515781ae26f9381f8332580398f9ba7c9e3016/README.md) keeps the earlier commands and settings.
