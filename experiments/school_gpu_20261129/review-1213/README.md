# review-1213: school GPU runs after the presentation (December 13 – January 2)

Every script here reads the saved records of the earlier runs in `experiments/school_gpu_20261129/` and adds one stage. Each file starts with a docstring that says **why it exists**, what it reads, what it writes and how to call it. Read that docstring before running anything. Results and charts are summarised in the [project overview on `main`](https://github.com/jaeiko/reasoning-handoff/tree/main#-after-the-presentation-december-13--january-2).

> [!WARNING]
> **Do not edit, move or reformat the `.py` and `.sh` files in this folder**, even a comment. The school server runs copies of them and checks their SHA-256 against each file's `PINNED` list, `../release-files.json` and `../upstream-files.json`. A changed copy changes the plan fingerprint of its record folder and the run stops. The same applies to the files they pin in the parent folder (`study.py`, `boundaries.py`, `measurement/`). Add a new script instead, and import from the old one.
>
> **Never publish GPQA-Diamond question text** (records, logs, READMEs, issues).

## How it runs

- The server does not use git. Files are copied to `review-1213/` there, and the record folders (stores) live next to them. Stores are not in this repository.
- Two GPUs, one job per card: `qwen3_4b` on one, `qwen3_8b` on the other. Never run two timed jobs on one card.
- Saved records are skipped, so a stopped stage starts again where it was. Long queues are started with `setsid nohup bash <queue>.sh …` (see the first lines of each `.sh`).
- Seed 17 everywhere, with the question order and preparation of the November 29 release.
- Tests: `python -m pytest experiments/school_gpu_20261129/review-1213` (no GPU).

## The scripts, in the order they were written

| Date | Script | What it answers | Store on the server |
|---|---|---|---|
| 12/13 | `resume_fixed.py` | Finish the plain continuation stopped on 12/9 (1,134 of 1,400 rows), under the same locks | the November 29 study folders |
| 12/13 | `seam_test.py` | Does the line break after the received reasoning make the receiver stop thinking? Yes: on MMLU-Pro it wrote no reasoning in 267 of 515 partial handoffs | diagnostic |
| 12/13 | `gate_branch.py`, `gate_probe.py` | Can the receiver judge the received reasoning first (keep or discard), then branch? The receiver almost never discards, even when it names the contradiction | diagnostic |
| 12/13 | `gate_run.py`, `gate_report.py`, `gate_compare.py` | The judge-then-solve run with every output generated fresh; continues **directly at the cut** (no line break). Its `alone` records are the solo baseline of the later runs | `run` |
| 12/14 | `careful_run.py`, `careful_report.py` | The receiver gets a **review cue** before it continues. The cue ends mid-sentence so the receiver writes on instead of closing its thinking | `careful-user` |
| 12/18 | `handoff_audit.py`, `handoff_check.py` | Is every handoff what it should be (provider request, received prefix, receiver request rebuilt and compared)? Reads records only | output files |
| 12/18 | `vllm_speed.py`, `vllm_latency.py` | Latencies under vLLM. The runs used transformers at batch size 1, where 4B and 8B decode at about the same speed; this measures both under vLLM and re-prices the recorded token counts | `speed-*.json` |
| 12/21 | `steps_pilot.py` | Which prompt form makes the provider write the ten step markers? The request as a system message, with the thinking started by `Step 1:` | diagnostic |
| 12/22 | `steps_run.py` (v6) | **Ten-step handoff**: the provider writes ten marked steps, the receiver gets steps 1..n and answers at once or reviews and continues | `steps-v6` |
| 12/27 | `followup_run.py`, `followup_queue.sh` | **Self-handoff control** (a model continues its own steps with the same cue) and **GPQA-Diamond** (70 questions; one question with an option label in its text is left out) | `followup-1227` |
| 12/27 | `followup_more.py`, `followup_queue_more.sh` | 230 more MMLU-Pro test questions and the other 127 GPQA-Diamond questions, control first | `followup-more-1227` |
| 1/2 | `close_replay.py` | Fix for **unclosed thinking**: 137 of 1,757 receiver requests in `steps-v6` wrote the answer inside the thinking and ended without `</think>`, so strict scoring fails them. Re-asks exactly those with the same prompt and seed, forces `</think>`, samples only the answer | `steps-v6-close` |
| 1/2 | `close_followup.py` | The same rule for the `followup-1227` and `followup-more-1227` records. Imports `close_replay.py`; keep that file's names and `RULE` unchanged | its own store |
| 1/2 | `small_receivers.py`, `small_receivers_queue.sh` | Qwen3-1.7B and Qwen3-0.6B receive the 8B's steps 1, 3, 5, 7 from `steps-v6` on the 70 MMLU-Pro questions. One question first, all 70 only if clean. The go/no-go rule is fixed in the docstring; do not change it once records exist | `small-receivers-0115` |

Every `test_*.py` tests the script of the same name.

## Status on January 2, 2027

| Stage | State |
|---|---|
| `run`, `careful-user`, `steps-v6`, `followup-1227` | Finished (the 8B receiver of `run` was stopped on purpose on 12/14; see `careful_run.py`) |
| `followup-more-1227` | Running on both GPUs, expected to end about January 15 |
| `small_receivers.py` | Queued. Starts by itself on each card after `followup_queue_more.sh` ends (up to about 5 hours). Approved for 70 questions; 300 needs a new decision |
| `close_replay.py`, then `close_followup.py`, then the earlier judge's remaining items | Written and checked without a model. Run only after the small-receiver trial ends, about 20 minutes on both GPUs |

Until `close_replay.py` has run, report ten-step results two ways: **strict** (the protocol) and **lenient** (the answer written in the unclosed thinking is read). The analysis scripts that produced the numbers on `main` are on the server in `claude-check/steps-1227/` (`mid3.py`, `tab.py`, `ctl.txt`, `gp.txt`).
