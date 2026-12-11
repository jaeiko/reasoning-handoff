# 🧩 Reasoning Handoff

Can a smaller model draft enough of a solution to save a larger model time? Can a larger model leave a smaller model enough information to solve a problem it misses alone? Team Quokka at Sungkyunkwan University tested both questions by passing partial solutions between **Qwen3-4B and Qwen3-8B**.

The **provider** starts solving the problem. The **receiver** gets the original question and a prefix of that solution. It can answer immediately or continue thinking from the last token. We save the text, cut position, answer and cost so that each result can be traced back to the request that produced it.

[Experiment branches](#experiment-branches) · [A real handoff](#a-real-handoff) · [Run the local check](#-run-the-local-check)

## 🔬 What we tested

| Experiment | Where the provider stops | What the receiver does |
|---|---|---|
| Online handoff | A cap on **generated** reasoning tokens, or the model’s own earlier stop. AIME caps are 8,192, 16,384 and 36,864. MMLU-Pro caps are 256, 512 and 1,024. | Answers immediately or continues the received draft. The question and fixed closing instruction sit outside the provider budget. |
| Offline handoff | The first 25%, 50%, 75% or 100% of a completed reasoning trace, by token count. | Receives that prefix. An immediate answer and continued reasoning are separate runs. |
| Step-boundary handoff | The provider marks ten steps. Each observed end marker defines a cut. | The school runner and the offline LogiQA/ZebraLogic implementation have different timing coverage. See the branch guide below. |
| Content-based stopping | A separate experimental rule looks for enough information to finish before the answer becomes visible. | Answers from the selected clue. The fixed-cut results below use token budgets or percentages. |

```mermaid
flowchart LR
    Q["Original question"] --> P["Provider writes a partial solution"]
    P --> C["Choose the cut"]
    Q --> R["Receiver reads question and prefix"]
    C --> R
    R --> F["Close thinking and answer"]
    R --> G["Keep thinking open and continue"]
```

The **main baseline** is the receiver solving the same questions alone with thinking on. Two other controls measure the value of a draft. The receiver answers the question with thinking off, or starts from **its own** reasoning at the same cap or percentage. Every paired comparison fixes the question and seed. A planned 100% cut can still end earlier if the explicit correct answer appears before the end of the trace.

## Capstone results

These measurements use seed 17 on the 30 AIME 2025 problems and all 70 MMLU-Pro validation questions. Seconds and tokens are per-question means. Generated tokens count the provider through the actual cut plus the receiver’s new output. Reading the prefix takes time, and its length is recorded separately.

| Immediate-answer condition | Handoff | Receiver alone, thinking on | Mean time, handoff / alone | Mean generated tokens, handoff / alone |
|---|---:|---:|---:|---:|
| AIME, 4B → 8B, last offline cut before the explicit correct answer | 13/30 (43.3%) | 23/30 (76.7%) | 508.1 / 672.8 s | 12,629 / 15,158 |
| MMLU-Pro, 4B → 8B, original 75% offline prefix | 52/70 (74.3%) | 52/70 (74.3%) | 54.8 / 67.7 s | 1,343 / 1,543 |

- **Which baseline changes the conclusion?** On AIME, the first route saved about 165 seconds but lost ten correct answers. In reverse, the 8B draft helped the immediate 4B receiver reach 17/30, compared with 14/30 from its own stopped trace and 21/30 with full solo reasoning. One missed transfer counts in the 30 attempts.
- **Was the answer already visible?** The original MMLU-Pro prefix could name the correct choice. A revised CPU evaluation cut before explicit choice selection and gave 51/70. Its GPU time and generated-token cost are still pending.
- **Does “check the draft” help?** On identical screened AIME prefixes, plain continuation solved 299/420 conditions. An instruction to check and then continue solved 277/420. Seven cuts per direction reused the same 30 problems. After grouping identical prefixes, the instruction fixed six outcomes and changed nineteen previously correct outcomes to errors.

A transferred draft can save time or help a stopped receiver. The benefit depends on what the receiver would otherwise do and what the draft reveals. These runs cover one seed and one model family. Screening against the known answer is a retrospective evaluation. A stopping rule for new questions must work without that answer.

## A real handoff

**AIME 2025, `test/10` · seed 17 · 8B → 4B · immediate answer.** The problem asks for the sum of four integers derived from the intersections of a periodic function and a parabola. Below is the end of the actual receiver input. The bracketed text indicates omitted material.

```text
user: [original problem and answer-format instruction]
assistant: <think>
[earlier 8B reasoning omitted]
Therefore, the answer is a + b + c + d = 1 + 5 + 185 + 68

Considering the limited time by the user, I have to give the solution based on the thinking directly now.
</think>
```

The **4B receiver answered 259**. Its full solo run missed the question. The transmitted reasoning contained the four terms and did not contain the number 259. The provider generated 21,631 tokens through the cut and the receiver generated nine. The measured route took 963.5 seconds for this item. The fixed sentence and closing tag are used for an immediate answer. Plain continuation leaves the thinking block open.

Extra context can also reinforce an error. On `test/9`, the 8B receiver continued a 4B draft and returned **81**, the correct answer, at the 8,192-token cap. At the 36,864-token cap it returned **57**, which the longer draft had proposed. The logs show which input and answer changed. The internal cause is unknown.

## Experiment branches

| Branch | What to open and when to use it |
|---|---|
| [`main`](https://github.com/jaeiko/reasoning-handoff/tree/main) | Common CLI, model registry, solo and handoff pilot, and controlled v4 protocol. Start with the [pilot](docs/protocol.md) or [v4 guide](docs/protocol-v4.md). |
| [`claude/project-thread-hbytot`](https://github.com/jaeiko/reasoning-handoff/tree/claude/project-thread-hbytot) | School GPU code for fixed cuts, timestamp validation, receiver continuation, and AIME prompt calibration. [School measurement guide](https://github.com/jaeiko/reasoning-handoff/blob/0dd7c03886b087cea2fa789224e49bac3bc7bb3f/experiments/school_gpu_20261129/README.md) · [Subsequent review rerun](https://github.com/jaeiko/reasoning-handoff/blob/84b518563ee91f0cc802e0931127671ca9b9b1f7/experiments/school_gpu_20261129/review-1211/review_rerun.py). |
| [`experiment/aime-review-continuation`](https://github.com/jaeiko/reasoning-handoff/tree/experiment/aime-review-continuation) | Earlier test of whether a receiver can verify and repair an inherited AIME draft. The [screened runner](https://github.com/jaeiko/reasoning-handoff/blob/b35197d019b6ab54f2404762698917f28a75c7b6/experiments/school_gpu_20261129/review-1209/review_screened.py) fixes the prefix for comparison with plain continuation. |
| [`experiment/online-same-cap-control`](https://github.com/jaeiko/reasoning-handoff/tree/experiment/online-same-cap-control) | AIME control in which the receiver uses its own reasoning at the same cap and receives the same closing sentence. [Control implementation](https://github.com/jaeiko/reasoning-handoff/blob/beb5a3fdccae50f2449ea03b02d2ab5d2864980a/experiments/school_gpu_20261129/continuous_time/online_self_cap.py). |
| [`experiment/colab-a100-4b-8b`](https://github.com/jaeiko/reasoning-handoff/tree/experiment/colab-a100-4b-8b) | [Colab A100 notebook](https://github.com/jaeiko/reasoning-handoff/blob/4cb4d81027a92c81eaf45564795c859343bce670/colab/a100_logiqa_qwen3_4b_8b.ipynb) for the Qwen3-4B/8B LogiQA pilot. |
| [`feat/offline-exposure-judgment`](https://github.com/jaeiko/reasoning-handoff/tree/feat/offline-exposure-judgment) | Flags possible answer disclosure during generation and judges the candidates offline. Includes force-answer and free-generation controls with room for the final answer. [Scoring guide](https://github.com/jaeiko/reasoning-handoff/blob/8e8cf324d2e13efc228519a35cd4eca77de69749/docs/offline-exposure-judgment.md). |
| [`feat/ten-step-handoff`](https://github.com/jaeiko/reasoning-handoff/tree/feat/ten-step-handoff) | Offline LogiQA and ZebraLogic experiment using ten end markers, with immediate-answer and continuation runs. The stored-trace version lacks timing to each original step. [Step experiment and commands](https://github.com/jaeiko/reasoning-handoff/blob/9e50deff3e39d5caa2a153cb7c0278569f855b50/experiments/ten_step_offline/README.md). |

The December 11 capstone source package uses [`0dd7c03`](https://github.com/jaeiko/reasoning-handoff/tree/0dd7c03886b087cea2fa789224e49bac3bc7bb3f). Branch heads can move as new prompts are tested.

## 🛠 Run the local check

From a clone of `main`, use Python 3.11 or newer. The small synthetic fixture exercises the command sequence without downloading model weights.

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

Synthetic records carry a flag and have no GPU timing. For a GPU pilot, use the [server instructions](docs/server-runbook.md) and [CUDA environment guide](docs/environment-profiles.md). The v2 pilot starts with `bash scripts/server_setup.sh` followed by `bash scripts/run_pilot.sh smoke`. To inspect the fixed-cut runner that the school study uses, open its branch in a fresh directory:

```bash
git clone --single-branch --branch claude/project-thread-hbytot \
  https://github.com/jaeiko/reasoning-handoff.git school-handoff
cd school-handoff
python scripts/run_fixed_cut_continuation.py --help
```

## Inspect a run

| File in a pilot run | What it tells you |
|---|---|
| `manifest.json` and `plan.json` | Model revisions, environment, input hashes and planned conditions |
| `records/*.json` | Actual prompt, generated trace, sent prefix, response, scoring status and measured cost |
| `logs/events.jsonl` and `audit.json` | Generation events, transfer failures and checks on saved records |

For a transfer at 25%, use the provider time measured at that token and the measured receiver time. The cost of acquiring a complete offline trace is a separate figure. Report missing times and undelivered attempts explicitly. Raw prompts and run directories stay in controlled research storage.

<details>
<summary>Protocol history, datasets and reproducibility notes</summary>

The [original project guide in Korean](https://github.com/jaeiko/reasoning-handoff/blob/f8515781ae26f9381f8332580398f9ba7c9e3016/README.md) preserves earlier commands and model settings. The [evaluation revisions](docs/evaluation-revisions-2026-11-25.md) describe paired questions, failed responses, human exposure review, receiver seeds and a matched-length control. The [audit guide](docs/auditing.md) explains missing records and scoring. The baseline runner's formal equivalence scorer for OlympiadBench remains incomplete.

See [model selection](docs/models.md), [dataset support](docs/datasets.md), [AIME input repair](docs/aime25-input-repair.md) and [v2 output handling](docs/smoke-v2.md) for implementation details. The measured pair used [Qwen3-4B](https://huggingface.co/Qwen/Qwen3-4B) and [Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B). The benchmarks are [AIME 2025](https://huggingface.co/datasets/math-ai/aime25) and [MMLU-Pro](https://huggingface.co/datasets/TIGER-Lab/MMLU-Pro). [Reasoning that Travels](https://arxiv.org/abs/2605.28913) studies the force-answer and continuation comparison.

</details>
