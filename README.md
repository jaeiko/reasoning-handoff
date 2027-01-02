# 🧩 Reasoning Handoff

**When can one model finish another's work?** This repository holds the code for a bidirectional study of reasoning handoff between **Qwen3-4B and Qwen3-8B**. It is Team 12 (Quokka)'s project for SWE3028 Capstone Design at Sungkyunkwan University, Fall 2026.

A **provider** model starts solving a problem. We cut its reasoning and give the original question plus the cut reasoning to a **receiver** model. The receiver either answers right away or keeps reasoning from the last token. Every run saves the text that was passed, the cut position, the answer, and the time and tokens it cost.

[Research questions](#-research-questions) · [Results](#-results-in-the-final-presentation-december-18) · [After the presentation](#-after-the-presentation-december-13--january-2) · [Running now](#-running-now-and-next-steps-as-of-january-2-2027) · [A real handoff](#-a-real-handoff) · [Branches](#-branches) · [Run it](#-run-the-local-check)

## 👥 Team

| Member | Role |
|---|---|
| Chaeseon Hwang | Related-work survey, overall results analysis, proposal presentation |
| Boyeong Ryu | Dataset research and selection, overall results analysis, funding and paperwork |
| Jaejun Kim | Handoff code, AIME 2025 and MMLU-Pro experiments on the school GPUs |
| Suhha Kim | LogiQA handoff experiments, BBH pilot and its follow-up plan, midterm demo |

Advisor: Professor Tamer Abuhmed.

## ❓ Research questions

| Direction | Question | Main comparison |
|---|---|---|
| **4B drafts → 8B answers** | Can we save time while keeping most of the 8B model's accuracy (at most a 20% relative drop)? | 8B alone, thinking on |
| **8B drafts → 4B answers** | Can a stronger draft help 4B solve questions it misses alone? | 4B alone, thinking on |

We also measure the receiver alone with thinking off, and the receiver's **own** reasoning cut at the same point. That last control tells us whether the other model's draft helped, or whether stopping early did the work.

### How the handoff point is chosen

| Mode | Where the provider stops | Settings |
|---|---|---|
| **Online** | At a cap on generated reasoning tokens, or earlier if it finishes | AIME: 8,192 · 16,384 · 36,864. MMLU-Pro and LogiQA: 256 · 512 · 1,024 |
| **Offline** | The first 25%, 50%, 75% or 100% of a finished reasoning trace | Same four cuts on every dataset |

```mermaid
flowchart LR
    Q["Original question"] --> P["Provider writes a partial solution"]
    P --> C["Cut at a token cap or a share of the trace"]
    Q --> R["Receiver reads question + cut reasoning"]
    C --> R
    R --> F["Answer right away"]
    R --> G["Keep reasoning, then answer"]
```

To answer right away, the receiver gets the cut reasoning, then our advisor's sentence and the closing tag:

```text
Considering the limited time by the user, I have to give the solution based on the thinking directly now.
</think>
```

**Answer screening.** If the passed reasoning already contained the correct answer, we cut it just before the answer first appears. The main results below use only these screened drafts. All runs use seed 17.

## 📊 Results in the final presentation (December 18)

### AIME 2025 and MMLU-Pro: the receiver answers right away

30 AIME 2025 problems and all 70 MMLU-Pro validation questions. Time and tokens are end to end, from the start of the provider's reasoning to the receiver's answer, and are compared with the receiver solving alone. Generated tokens count the provider's output through the cut plus the receiver's new output.

| Setting | Correct answers | Time | Tokens | Against our goal |
|---|---|---:|---:|---|
| MMLU-Pro, 4B → 8B, offline 75% | 51/70 vs 52 (8B alone) | −29%\* | −24% | ✅ Within 20% limit |
| MMLU-Pro, 4B → 8B, online 1,024 | 48/70 vs 52 (8B alone) | −57% | −53% | ✅ Within 20% limit |
| AIME, 4B → 8B, online 36,864 | 13/30 vs 23 (8B alone) | −24.5% | −16.7% | ❌ Beyond 20% limit |
| AIME, 8B → 4B, online 36,864 | 17/30 vs 14 own trace, 21 alone | −7.5% | −17% | +3 over own trace |
| MMLU-Pro, 8B → 4B, offline 100% | 49/70 vs 47 own trace, 51 alone | −24% | −31% | +2 over own trace |

\*Estimated from per-question records. The newly screened MMLU-Pro cuts were not re-timed on the GPU.

- **AIME, 4B → 8B.** At the last screened offline cut the whole route took **508.6 s and 12,629 generated tokens** per problem (4B wrote 12,620, 8B added 8.7). 8B alone took 672.8 s and 15,158 tokens.
- **MMLU-Pro, 4B → 8B, 75% cut.** 51/70 at 48.3 s\* and 1,179 tokens, against 52/70 at 67.7 s and 1,543 tokens for 8B alone.
- **AIME, 8B → 4B.** The 8B draft gave 17/30, three more than 4B's own reasoning cut at the same point. With 30 questions the paired test gives p = 0.45, so we read this as a trend.
- **No condition beat the receiver solving alone with thinking on.** Short MMLU-Pro solutions pass enough to keep accuracy at a much lower cost. On long AIME solutions, the smaller model's partial reasoning is not enough.

### LogiQA: when should the receiver keep reasoning?

100 LogiQA questions, both directions, Qwen3-4B and Qwen3-8B on an NVIDIA A100. The same receiver got the same draft twice: once it had to **answer right away**, once it could **keep reasoning**.

| Finding | Numbers |
|---|---|
| The provider hit the 512-token cap, and the receiver kept writing | 147 of 147 |
| The provider had already closed its reasoning, and the receiver kept writing | 0 of 52 |
| Drafts that stopped before discussing all four options | 67 of 147. In 64 of them the receiver took up a new option |
| Accuracy, answer right away → keep reasoning, **options left** | 72% → **81%** (710 pairs, six cut points) |
| Accuracy, answer right away → keep reasoning, **all four covered** | 73% → 71% (392 pairs) |
| Wrong finished drafts that the receiver corrected | **0 of 41** |

**A simple rule.** Keep reasoning only when the draft stopped with answer options left. Otherwise answer right away. Replayed on 597 saved online handoffs (100 questions × 2 directions × 3 caps, minus 3 empty drafts), the rule got **472 correct, the same as always continuing, with 9.5% fewer generated tokens** (1,246 vs 1,377 per handoff). Answering right away got 440.

**Limits.** One seed, one model pair and 100 questions, and we found the rule in this same data. The two modes used different sampling settings. Next we fix the rule first, then test it on new questions, more seeds and another model pair.

## 🔬 After the presentation (December 13 – January 2)

The work since the final presentation ran on the school GPUs with the same two models, seed 17 and the same questions. The code is in `experiments/school_gpu_20261129/review-1213/` on [`claude/project-thread-d6tygy`](https://github.com/jaeiko/reasoning-handoff/tree/claude/project-thread-d6tygy). Each script there starts with a docstring that says why it exists and what it reads and writes. The [review-1213 README](https://github.com/jaeiko/reasoning-handoff/blob/claude/project-thread-d6tygy/experiments/school_gpu_20261129/review-1213/README.md) lists them in order.

**What changed in the handoff.** Three problems in the earlier handoff format were found and fixed before these runs:

- **The seam.** The earlier prompt put a line break after the cut reasoning. That is where Qwen3 usually writes `</think>`, so on MMLU-Pro the receiver closed its thinking at once in 267 of 515 partial handoffs (`seam_test.py`). Since December 13 the receiver continues directly at the cut (`gate_run.py`).
- **A review cue.** When the receiver keeps reasoning, a short sentence asks it to check the received reasoning against the problem first (`careful_run.py`, December 14). The cue ends in the middle of a sentence so that the receiver has to write on. A cue that ended with a full stop made the receiver close its thinking and answer at once.
- **Unclosed thinking.** Some receivers wrote `<answer>X</answer>` inside their thinking and ended the message without `</think>`. The answer grammar only starts after `</think>`, so strict scoring marks these as failures (137 of 1,757 requests in the ten-step run). `close_replay.py` re-asks exactly those requests with the same prompt, seed and thinking, then forces `</think>` and samples only the answer. It is written and checked but **not run yet** (see the queue below). Until then, the charts below read the answer written in the thinking (lenient scoring) and the text gives the strict number too.

### Keep reasoning after a review, fixed cuts (December 14)

Same cuts as the presentation (offline 25–100% of a finished trace, online token caps). The receiver reviews and keeps reasoning. Correct answers out of 70 (MMLU-Pro) and 30 (AIME, drafts screened before the answer).

| Setting | 25% | 50% | 75% | 100% | Online caps | Receiver alone |
|---|---|---|---|---|---|---|
| MMLU-Pro, 4B → 8B | 52 | 55 | 55 | 51 | 57 · 54 · 53 (256 · 512 · 1,024) | 8B 52 |
| MMLU-Pro, 8B → 4B | 49 | 51 | 50 | 51 | 51 · 50 · 51 | 4B 51 |
| AIME, 4B → 8B | 22 | 21 | 22 | 21 | 17 · 22 · 21 (8,192 · 16,384 · 36,864) | 8B 23 |
| AIME, 8B → 4B | 22/29 | 22/29 | 23/29 | 23/29 | 21 · 22 · 23 | 4B 21 |

Keeping reasoning brings accuracy back to about the receiver alone, but the whole route then takes as long as the receiver alone or longer (MMLU-Pro 4B → 8B: 76–93 s per question against 61 s for 8B alone), so the time saved in the presentation disappears. MMLU-Pro drafts at later cuts may already state the answer; they were not screened here.

### Ten-step handoff (December 22, `steps_run.py` v6)

The provider is asked to write its reasoning in ten marked steps (`Step 1:` … `[END STEP 10]`). The receiver gets steps 1 to n and either answers at once or reviews and keeps reasoning.

![Ten-step handoff on MMLU-Pro](docs/figures/ten_step_mmlupro.png)

- **MMLU-Pro.** Reviewing and continuing stays at or above the receiver alone at most steps. Answering at once only catches up at the last steps.
- **AIME.** Drafts that already state the answer are removed, so later steps keep mostly hard questions. On the questions kept, 4B → 8B got 36% (8B alone 71% on the same questions) and 8B → 4B 39% (4B alone 47%). The handoff is below the receiver alone at every step, so AIME was not extended.

### Is it the other model, or just stopping and restarting? (December 27)

Every earlier handoff went to the **other** model. The self-handoff control gives a model **its own** ten steps, with the same text and cue (`followup_run.py`). GPQA-Diamond (70 questions) was added as a third dataset.

![Self-handoff control on MMLU-Pro](docs/figures/self_handoff_mmlupro.png)

![Self-handoff control on GPQA-Diamond](docs/figures/self_handoff_gpqa.png)

- **8B → 4B vs 8B → 8B (MMLU-Pro):** −1.9 points on average [−4.3, +0.3], with 32% less time and 42% lower cost at API prices. Strict scoring: −11.6 points, because the 4B leaves its thinking unclosed more often.
- **4B → 8B vs 4B → 4B (MMLU-Pro):** +4.0 points [+0.4, +8.6], at 2.35 times the cost.
- **GPQA-Diamond:** 8B alone 36/70, 4B alone 33/70, so the two models are close and no difference is significant.

### Does the handoff beat a cheaper option? (January 2)

Against the best alternative that costs the same or less (either model alone, plain or in ten steps, or the provider answering at once), over 40 conditions on MMLU-Pro and GPQA: **better in 14, equal in 5, worse in 21** (lenient scoring; strict 8/1/31). The largest gain was 4 questions and none is significant. Continuing does beat the provider answering at once at the same step (8B → 4B: +5.6 points on MMLU-Pro, +7.6 on GPQA), but it costs more. Limits: one seed, exposed answers not removed, and no control that simply retries the receiver alone.

## ⏳ Running now and next steps (as of January 2, 2027)

Everything runs on the two school GPUs, one job per card, in this order. Each step starts only after the one before it ends.

| Order | Job | Script (in `review-1213/`) | Expected |
|---|---|---|---|
| 1 | 230 more MMLU-Pro test questions and 127 more GPQA-Diamond questions, self-handoff control first | `followup_more.py` via `followup_queue_more.sh` | About January 15 |
| 2 | Qwen3-1.7B and Qwen3-0.6B receive the 8B's steps 1, 3, 5, 7 on the 70 MMLU-Pro questions. One question first, all 70 only if it finishes cleanly. The go/no-go rule is fixed in the docstring | `small_receivers.py` via `small_receivers_queue.sh` | Up to 5 hours after step 1 |
| 3 | Re-ask the unclosed-thinking requests, then the earlier judge's remaining items | `close_replay.py`, `close_followup.py` | About 20 minutes on both GPUs |

- The 70-question small-receiver trial is approved. Going to 300 questions needs a new decision.
- **Target venue:** the Insights from Negative Results workshop (NAACL 2027), direct submission deadline February 5 (AoE), 4 pages. ACL 2027 workshops are the fallback. So far the results point to a negative result: between Qwen3-4B and Qwen3-8B, a handoff does not beat the best alternative of the same or lower cost.
- **Do not edit** the `.py` and `.sh` files in `review-1213/`, or the files they pin (`study.py`, `boundaries.py`, `measurement/`). The server checks their SHA-256 against `release-files.json`, `upstream-files.json` and each file's `PINNED` list, and a run stops if a copy differs. Add new scripts instead.
- **Never publish GPQA question text**, including in logs, READMEs or issues.

## 🔍 A real handoff

**AIME 2025 `test/10` · seed 17 · offline 100% cut · 8B → 4B · answer right away.** The problem asks where a period-4 sawtooth function meets the parabola x = 34y², with the sum of the y-values written as (a + b√c)/d.

| | 4B's own reasoning (34,078 tokens) | 8B's reasoning (21,631 tokens) |
|---|---|---|
| End of the passed reasoning | "…the sum is 15/34, and the answer is 15 + 0 + 1 + 34 = 50." | "√4625 = 5√185 … the sum is (1 + 5√185)/68 … a + b + c + d = 1 + 5 + 185 + 68" |
| 4B's answer | **50**, wrong (also 50 when solving alone) | **259**, correct |

The end of the receiver input:

```text
user: [original problem and answer-format instruction]
assistant: <think>
[earlier 8B reasoning omitted]
Therefore, the answer is a + b + c + d = 1 + 5 + 185 + 68

Considering the limited time by the user, I have to give the solution based on the thinking directly now.
</think>
```

The passed reasoning held the four values but not the number 259. The hard part was finding them. With them in hand, only the last addition was left for 4B.

## 🌿 Branches

`main` holds this overview and the shared code. Each experiment has its own branch, with its own README, files and commands. These branches are not merged into `main`.

**AIME 2025, MMLU-Pro and GPQA-Diamond, on the school GPUs**

| Branch | What it is for | Start with | Status |
|---|---|---|---|
| [`claude/project-thread-d6tygy`](https://github.com/jaeiko/reasoning-handoff/tree/claude/project-thread-d6tygy) | **Latest school GPU code. Use this one.** Everything on `claude/project-thread-hbytot`, plus the self-handoff control, GPQA-Diamond, the larger question sets, the small-receiver trial and `close_followup.py` | [`review-1213/README.md`](https://github.com/jaeiko/reasoning-handoff/blob/claude/project-thread-d6tygy/experiments/school_gpu_20261129/review-1213/README.md) | Running on the school GPUs until about January 15 |
| [`claude/project-thread-hbytot`](https://github.com/jaeiko/reasoning-handoff/tree/claude/project-thread-hbytot) | **Main study** of the presentation (fixed cuts, answer screening, one-clock timing, reports) and the runs up to the ten-step stage and `close_replay.py` | [`scripts/run_fixed_cut_continuation.py`](https://github.com/jaeiko/reasoning-handoff/blob/claude/project-thread-hbytot/scripts/run_fixed_cut_continuation.py) | Same code as the branch above without the December 27 – January 2 additions |
| [`experiment/online-same-cap-control`](https://github.com/jaeiko/reasoning-handoff/tree/experiment/online-same-cap-control) | **Control.** The receiver answers from its own AIME reasoning, cut at the same token cap and closed with the same sentence. `online_self_cap.py` exists only here | [`online_self_cap.py`](https://github.com/jaeiko/reasoning-handoff/blob/experiment/online-same-cap-control/experiments/school_gpu_20261129/continuous_time/online_self_cap.py) | Finished. "Own trace" numbers in the results above |
| [`experiment/aime-review-continuation`](https://github.com/jaeiko/reasoning-handoff/tree/experiment/aime-review-continuation) | **First review follow-up** (December 9–10): the receiver is asked to check the AIME draft before continuing | [`review_continue.py`](https://github.com/jaeiko/reasoning-handoff/blob/experiment/aime-review-continuation/experiments/school_gpu_20261129/review-1209/review_continue.py) | Finished. Replaced by `careful_run.py` on the branches above |

The two `claude/project-thread-…` names come from the Claude sessions that pushed them. They were kept because those sessions still push there. Once the runs end, the two can be merged into one branch with a descriptive name.

**LogiQA**

| Branch | What it is for | Start with | Status |
|---|---|---|---|
| [`feat/logiqa-online-continuation`](https://github.com/jaeiko/reasoning-handoff/tree/feat/logiqa-online-continuation) | **Complete LogiQA code.** The pipeline below, plus online handoffs where the receiver keeps reasoning, the scripts that recompute the slide numbers, and the two demo programs | [`demo/`](https://github.com/jaeiko/reasoning-handoff/tree/feat/logiqa-online-continuation/demo), [`experiments/logiqa_option_coverage/`](https://github.com/jaeiko/reasoning-handoff/tree/feat/logiqa-online-continuation/experiments/logiqa_option_coverage) | Finished. Slides 13–20 |
| [`feat/offline-exposure-judgment`](https://github.com/jaeiko/reasoning-handoff/tree/feat/offline-exposure-judgment) | **Base pipeline.** Offline handoffs (answer right away and keep reasoning), online handoffs that answer right away, answer-exposure judgment, Vast.ai scripts | [`scripts/run_logiqa_pipeline.sh`](https://github.com/jaeiko/reasoning-handoff/blob/feat/offline-exposure-judgment/scripts/run_logiqa_pipeline.sh) | Finished. Included in the branch above. PR #16 is open |
| [`feat/ten-step-handoff`](https://github.com/jaeiko/reasoning-handoff/tree/feat/ten-step-handoff) | **Ten steps on LogiQA and ZebraLogic.** The provider writes ten marked steps and is cut after each one, offline | [`experiments/ten_step_offline/`](https://github.com/jaeiko/reasoning-handoff/tree/feat/ten-step-handoff/experiments/ten_step_offline) | Code only. No results in the repository |
| [`experiment/colab-a100-4b-8b`](https://github.com/jaeiko/reasoning-handoff/tree/experiment/colab-a100-4b-8b) | **Pilot.** The first 4B/8B LogiQA run in a Colab A100 notebook, and the 1.7B/4B setup for one 12 GB RTX 5070 | [`a100_logiqa_qwen3_4b_8b.ipynb`](https://github.com/jaeiko/reasoning-handoff/blob/experiment/colab-a100-4b-8b/colab/a100_logiqa_qwen3_4b_8b.ipynb) | Finished. Superseded by the branches above |

**How they build on each other**

- `claude/project-thread-d6tygy` has all the code of `claude/project-thread-hbytot` (merged, not fast-forwarded). Both start from the school GPU release of November 29 (`experiments/school_gpu_20261129/`).
- `experiment/online-same-cap-control` and `experiment/aime-review-continuation` start from earlier versions of `claude/project-thread-hbytot`.
- The LogiQA branches `feat/logiqa-online-continuation` and `feat/ten-step-handoff` both start from `feat/offline-exposure-judgment`.

The two LogiQA demo clips are a live Qwen3-1.7B → Qwen3-4B run on an RTX 5070 (slide 15) and a replay of the 600 saved A100 handoffs (slide 18). Both programs are in [`demo/`](https://github.com/jaeiko/reasoning-handoff/tree/feat/logiqa-online-continuation/demo).

## 🛠 Run the local check

From a clone of `main`, with Python 3.11 or newer. The small synthetic fixture runs the whole command sequence without downloading model weights.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
handoff run --config configs/pilot_qwen3_4b_8b_v2.json \
  --data tests/fixtures/synthetic.jsonl --output runs/mock \
  --backend mock --stage all
handoff summarize runs/mock --allow-synthetic
handoff audit runs/mock
```

Synthetic records are flagged and carry no GPU timing. For a real GPU run, see the [server runbook](docs/server-runbook.md) and the [CUDA environment guide](docs/environment-profiles.md). To run the school GPU study, clone its latest branch:

```bash
git clone --single-branch --branch claude/project-thread-d6tygy \
  https://github.com/jaeiko/reasoning-handoff.git school-handoff
cd school-handoff
python scripts/run_fixed_cut_continuation.py --help
```

## 📁 Inspect a run

| File in a run | What it tells you |
|---|---|
| `manifest.json`, `plan.json` | Model revisions, environment, input hashes and planned conditions |
| `records/*.json` | Prompt, generated trace, passed prefix, response, scoring and measured cost |
| `logs/events.jsonl`, `audit.json` | Generation events, failed transfers and checks on saved records |

For a cut at 25%, the cost uses the provider's time stamp at that token plus the receiver's measured time, not the time of the full provider run. Missing times and undelivered attempts are reported, not dropped. Raw prompts and run folders stay in our research storage.

<details>
<summary>Datasets, models, related work and older notes</summary>

- **Models:** [Qwen3-4B](https://huggingface.co/Qwen/Qwen3-4B) and [Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B). See [model selection](docs/models.md).
- **Datasets:** [AIME 2025](https://huggingface.co/datasets/math-ai/aime25), [MMLU-Pro](https://huggingface.co/datasets/TIGER-Lab/MMLU-Pro) and [LogiQA 2.0](https://github.com/csitfun/LogiQA2.0). See [dataset support](docs/datasets.md) and [AIME input repair](docs/aime25-input-repair.md).
- **Related work:** [Reasoning that Travels](https://arxiv.org/abs/2605.28913) compares answering right away with continuing. [Off-Trajectory Reasoning](https://arxiv.org/abs/2510.06410) studies reasoning that starts from another model's trace. Our study adds both directions in one setup, cuts placed before the correct answer, the receiver's own trace as a control, and end-to-end time and tokens that include the provider.
- **Protocol notes:** [pilot protocol](docs/protocol.md), [v4 protocol](docs/protocol-v4.md), [evaluation revisions](docs/evaluation-revisions-2026-11-25.md), [audit guide](docs/auditing.md) and [v2 output handling](docs/smoke-v2.md). Most notes in `docs/` are working notes in Korean.
- The [original Korean project guide](https://github.com/jaeiko/reasoning-handoff/blob/f8515781ae26f9381f8332580398f9ba7c9e3016/README.md) keeps earlier commands and model settings.

</details>
