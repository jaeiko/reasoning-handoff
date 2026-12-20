# 🧩 Reasoning Handoff

**When can one model finish another's work?** This repository holds the code for a bidirectional study of reasoning handoff between **Qwen3-4B and Qwen3-8B**. It is Team 12 (Quokka)'s project for SWE3028 Capstone Design at Sungkyunkwan University, Fall 2026.

A **provider** model starts solving a problem. We cut its reasoning and give the original question plus the cut reasoning to a **receiver** model. The receiver either answers right away or keeps reasoning from the last token. Every run saves the text that was passed, the cut position, the answer, and the time and tokens it cost.

[Research questions](#-research-questions) · [Results](#-results) · [A real handoff](#-a-real-handoff) · [Branches](#-branches) · [Run it](#-run-the-local-check)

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

## 📊 Results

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

| Branch | What it holds | In the presentation |
|---|---|---|
| [`main`](https://github.com/jaeiko/reasoning-handoff/tree/main) | Shared CLI, model registry, solo and handoff pilot, controlled v4 protocol, tests | Method (slides 4–5) |
| [`claude/project-thread-hbytot`](https://github.com/jaeiko/reasoning-handoff/tree/claude/project-thread-hbytot) | **School GPU study for AIME 2025 and MMLU-Pro**: fixed cuts, answer screening, one-clock timing, reports, receiver-continuation follow-up | Slides 6–12 |
| [`experiment/online-same-cap-control`](https://github.com/jaeiko/reasoning-handoff/tree/experiment/online-same-cap-control) | AIME online control: the receiver's own reasoning at the same cap, with the same closing sentence | "Own trace" numbers on slides 10 and 12 |
| [`experiment/aime-review-continuation`](https://github.com/jaeiko/reasoning-handoff/tree/experiment/aime-review-continuation) | Follow-up: the receiver is asked to check the received AIME draft before continuing | Follow-up in progress |
| [`feat/offline-exposure-judgment`](https://github.com/jaeiko/reasoning-handoff/tree/feat/offline-exposure-judgment) | **LogiQA pipeline**: online and offline handoffs, answer right away vs keep reasoning, answer-exposure judgment, Vast.ai scripts | Slides 13–14, 16–17, 19–20 |
| [`feat/ten-step-handoff`](https://github.com/jaeiko/reasoning-handoff/tree/feat/ten-step-handoff) | The LogiQA pipeline plus an offline ten-step handoff for LogiQA and ZebraLogic | Follow-up in progress |
| [`experiment/colab-a100-4b-8b`](https://github.com/jaeiko/reasoning-handoff/tree/experiment/colab-a100-4b-8b) | Colab A100 notebook for the Qwen3-4B/8B LogiQA pilot | LogiQA pilot |

Each branch has its own README with its files and commands. The experiments behind every slide ran on the code in these branches. The two LogiQA demo clips (slide 15, a live Qwen3-1.7B → Qwen3-4B run on an RTX 5070, and slide 18, a replay of the 600 saved A100 handoffs) also use a small display wrapper in a local `demo/` folder that has not been pushed yet. The local 1.7B/4B setup for a 12 GB RTX 5070 is on [`experiment/colab-a100-4b-8b`](https://github.com/jaeiko/reasoning-handoff/tree/experiment/colab-a100-4b-8b) ([`configs/finishable_local_1_7b_4b.json`](https://github.com/jaeiko/reasoning-handoff/blob/experiment/colab-a100-4b-8b/configs/finishable_local_1_7b_4b.json)).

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

Synthetic records are flagged and carry no GPU timing. For a real GPU run, see the [server runbook](docs/server-runbook.md) and the [CUDA environment guide](docs/environment-profiles.md). To run the school GPU study, clone its branch:

```bash
git clone --single-branch --branch claude/project-thread-hbytot \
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
