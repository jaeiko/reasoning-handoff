# LogiQA option coverage

Recomputes the LogiQA numbers on slides 13, 16, 17, 19 and 20 of the final presentation from the saved run records. No model is run and the records are only read. Standard library only, Python 3.11 or newer.

```bash
cd experiments/logiqa_option_coverage
python run_all.py          # also writes results.txt, exit code 1 if a number differs
```

Each line of the output ends with the recomputed value. `[일치]` means it equals the number in the presentation, `[다름]` means it does not.

| File | What it does |
|---|---|
| `common.py` | Record paths, the text patterns that decide which options a draft discussed, pairing of the two answers from the same draft, confidence intervals |
| `logiqa_dataset.py` | Slide 13: question format and 8B solution length |
| `new_options.py` | Slide 16: 512-token cap, whether the receiver kept writing and which new options it took up |
| `gain_by_coverage.py` | Slide 17: accuracy gain split by "options left" and "all four covered", with robustness checks |
| `finished_drafts.py` | Slide 19: finished but wrong drafts that the receiver corrected |
| `rule_replay.py` | Slide 20: the switching rule replayed on the saved online handoffs |
| `ten_step_check.py` | The LogiQA ten-step numbers in the paper. Not part of `run_all.py`, run it on its own |
| `sample_drafts.py` | Prints random drafts with the automatic decision, for checking by hand |
| `results.txt` | Output of the last `run_all.py` |

## Records

The raw records are not in this repository. The scripts look for these folders in `runs/`, or in the folder named by `HANDOFF_RUNS`. The questions are read from `data/pilot_logiqa_100.jsonl`, or from the file named by `HANDOFF_LOGIQA`.

| Folder | Content |
|---|---|
| `vast_qwen3_4b_8b_logiqa100_fg_online` | Online, answer right away, and both models alone |
| `vast_qwen3_4b_8b_logiqa100_onlinefg_a`, `..._onlinefg_b` | Online, keep reasoning (`--stage online_fg`), 4B → 8B and 8B → 4B |
| `vast_qwen3_4b_8b_logiqa100_fg_r1_offline`, `..._fg_r2_offline` | Offline, answer right away and keep reasoning |
| `qwen3_1_7b_4b_local_logiqa100_offline` | Local 1.7B/4B run, answer right away |
| `ten_step_qwen3_4b_8b_logiqa100_prime` | Offline ten-step run, made with [`feat/ten-step-handoff`](https://github.com/jaeiko/reasoning-handoff/tree/feat/ten-step-handoff) |
| `trace_marks_claude_tenstep_logiqa100.jsonl` (a file) | Line-by-line judgments of the ten-step solutions |

## Line-by-line judgments

`ten_step_check.py` uses labels that say which lines of a solution already point to an option. The scripts that made them are in [`scripts/`](../../scripts). The judge sees the question and the numbered lines, but not the correct answer.

| Script | What it does |
|---|---|
| `build_trace_marking.py` | Splits the solutions into lines and builds an HTML page for reading and correcting the labels |
| `claude_mark_traces.py`, `codex_mark_traces.py` | Label the lines with the Claude or Codex command-line tool. Both write the same format and can resume |
| `summarize_claude_marks.py` | Receiver accuracy by how much of the correct answer the passed part revealed |

All 162 ten-step solutions were labeled by Claude Sonnet 5.5. Of the 199 solutions cut by percentage, 138 were labeled by Claude Sonnet 5.5 and 61 by Codex.

## Notes

- `new_options.py` corrects three automatic decisions by hand after reading the drafts. They are listed at the top of the file. The other scripts use the automatic patterns only.
- Mean tokens in `rule_replay.py` are over all 600 planned handoffs (1,240 against 1,370). Over the 597 usable ones they are 1,246 against 1,377. The saving is 9.5% either way.
- In `ten_step_check.py`, 62 of the 162 solutions have step boundaries recovered with a relaxed parser. The script also prints the result without them.
- Confidence intervals resample the 100 questions 4,000 times.
- The rule was found in this same data and has not been tested on new questions.
