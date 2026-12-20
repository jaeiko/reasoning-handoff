# 🔁 Follow-up: should the receiver check the draft?

> **Team 12 (Quokka) · SWE3028 Capstone Design, Sungkyunkwan University, Fall 2026**
> Bidirectional reasoning handoff between Qwen3-4B and Qwen3-8B. Start with the [project overview on `main`](https://github.com/jaeiko/reasoning-handoff/tree/main) for the research questions, the full results and the map of all branches.

This branch is a **follow-up still in progress**. Its results are not part of the final presentation, which mentions it only as ongoing work.

## The question

In the main study the receiver answers right away. Here it keeps reasoning, and we add a short cue asking it to check the received AIME reasoning before going on. The goal, from our advisor's feedback on December 9, is that the receiver keeps correct reasoning as it is and finds and repairs wrong reasoning. The final presentation shows why this matters: on LogiQA, the receiver corrected **0 of 41** wrong finished drafts when nobody asked it to check.

## 🗂 What is here

| Path | What it does |
|---|---|
| [`review-1209/review_continue.py`](experiments/school_gpu_20261129/review-1209/review_continue.py) | Same saved drafts as the plain continuation, plus a review cue at the end (`plan`, `canary`, `run`) |
| [`review-1209/review_screened.py`](experiments/school_gpu_20261129/review-1209/review_screened.py) | The same run on drafts cut before the correct answer appears (`check`, `run`) |
| [`review-1209/probe_cues.py`](experiments/school_gpu_20261129/review-1209/probe_cues.py), [`canary_gate.py`](experiments/school_gpu_20261129/review-1209/canary_gate.py), [`admit_canary.py`](experiments/school_gpu_20261129/review-1209/admit_canary.py) | Pick a cue, and hold the full run when the receiver skips its thinking too often |
| [`review-1209/switch_to_screened.py`](experiments/school_gpu_20261129/review-1209/switch_to_screened.py) | Stops the original-draft run after its next saved row and starts the screened run |

All paths are under `experiments/school_gpu_20261129/`. The rest of the branch is the school GPU study code of [`claude/project-thread-hbytot`](https://github.com/jaeiko/reasoning-handoff/tree/claude/project-thread-hbytot), which also holds the later versions of this follow-up (`review-1211/`, `review-1213/`).

## Design

- 30 AIME problems × 2 directions × 7 handoff points = 420 cells, seed 17.
- Same saved drafts, cut points, sampling and provider timing as the plain continuation. Only the cue is added.
- Drafts that already contained the answer are replaced by the earlier cut, just before the answer appears.
- Results are paired cell by cell with the plain continuation.

## 🌿 Other branches

| Branch | Purpose |
|---|---|
| [`main`](https://github.com/jaeiko/reasoning-handoff/tree/main) | Project overview, shared CLI, pilot protocol |
| [`claude/project-thread-hbytot`](https://github.com/jaeiko/reasoning-handoff/tree/claude/project-thread-hbytot) | School GPU study for AIME 2025 and MMLU-Pro |
| [`experiment/online-same-cap-control`](https://github.com/jaeiko/reasoning-handoff/tree/experiment/online-same-cap-control) | AIME online own-trace control |
| [`experiment/aime-review-continuation`](https://github.com/jaeiko/reasoning-handoff/tree/experiment/aime-review-continuation) | Follow-up: the receiver checks the draft before continuing |
| [`feat/logiqa-online-continuation`](https://github.com/jaeiko/reasoning-handoff/tree/feat/logiqa-online-continuation) | Complete LogiQA code: pipeline, online keep-reasoning, slide-number scripts and the two demo programs |
| [`feat/offline-exposure-judgment`](https://github.com/jaeiko/reasoning-handoff/tree/feat/offline-exposure-judgment) | Base LogiQA pipeline and answer-exposure judgment |
| [`feat/ten-step-handoff`](https://github.com/jaeiko/reasoning-handoff/tree/feat/ten-step-handoff) | Offline ten-step handoff for LogiQA and ZebraLogic |
| [`experiment/colab-a100-4b-8b`](https://github.com/jaeiko/reasoning-handoff/tree/experiment/colab-a100-4b-8b) | LogiQA pilot on a Colab A100 |

Working notes in `docs/` and some code comments are in Korean. The [original Korean project guide](https://github.com/jaeiko/reasoning-handoff/blob/f8515781ae26f9381f8332580398f9ba7c9e3016/README.md) keeps the earlier commands and settings.
