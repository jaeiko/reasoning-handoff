# 🔁 Follow-up: should the receiver check the draft?

> **Team 12 (Quokka) · SWE3028 Capstone Design, Sungkyunkwan University, Fall 2026**
> Bidirectional reasoning handoff between Qwen3-4B and Qwen3-8B. Start with the [project overview on `main`](https://github.com/jaeiko/reasoning-handoff/tree/main) for the research questions, the full results and the map of all branches.

This follow-up **finished on December 11 with a negative result**: the review cue made the receiver slightly worse. It is not part of the final presentation's results. The cue was then redesigned on the school GPU branches (see [What came next](#what-came-next)).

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

## 📊 Result (December 9–11)

The cue (`review_v3`) asked the receiver to check whether the reasoning so far was heading in the right direction, keep it if right, and find and redo the wrong part otherwise. It ended mid-sentence ("…Checking it against the problem, first,") so that the receiver kept thinking. Compared with the plain continuation of the same drafts, screened before the answer:

| Comparison | With the cue | Plain continuation | Only the cue right | Only plain right | Sign test |
|---|---:|---:|---:|---:|---:|
| 245 unique drafts | 134 | 147 | 6 | 19 | p = 0.015 |
| 4B → 8B (120) | 65 | 71 | 4 | 10 | p = 0.18 |
| 8B → 4B (125) | 69 | 76 | 2 | 9 | p = 0.065 |

Count unique drafts, not the 420 cells: cells that share a draft gave identical outputs. Mean time to the answer was 683 s with the cue against 649 s without.

An audit of the 244 handoffs found why:

- **No wrong finished draft was repaired** (0 of 15). On AIME Q10 and Q17 the 8B solves the problem alone but followed the 4B's wrong answer after a few hundred tokens of checking.
- In 53 of 244 handoffs the receiver called the received reasoning "my previous reasoning" and treated it as its own.
- In 91 of 244 the open ending made the receiver reread the problem instead of checking the reasoning.
- Drafts stopped just before the answer should stay right; 3 of 44 became wrong.
- Room to improve is small: of the 9 problems the 4B gets wrong, the 8B solves only 2 alone.

## What came next

- `review-1211/` (on [`claude/project-thread-hbytot`](https://github.com/jaeiko/reasoning-handoff/tree/claude/project-thread-hbytot)): cue candidates were first checked on drafts whose status is known (`calibrate_review.py`).
- `review-1213/` (on [`claude/project-thread-d6tygy`](https://github.com/jaeiko/reasoning-handoff/tree/claude/project-thread-d6tygy)): the seam was removed, the cue was rewritten (`careful_run.py`, December 14), and the ten-step and self-handoff runs followed. Results are on [`main`](https://github.com/jaeiko/reasoning-handoff/tree/main#-after-the-presentation-december-13--january-2).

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
