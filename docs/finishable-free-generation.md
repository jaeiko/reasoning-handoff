# Finishable handoff: receiver free generation

This extension starts from `experiment/grounded-finish-handoff` at
`e6bf3f1121443fb7b99a85f54379352f8d51f665`, the source used by
`main_finishable_e6bf3f1_v6`. It adds a comparison on the **same verified donor
packet**. It is separate from the server's later `bidirectional-followup-1127`
study, which uses different cohorts and donor cuts.

## Conditions fixed before running

Preparation remains opt-in. Without `--receiver-free-generation`, the original
seven conditions and their order remain unchanged. With the flag, add:

| Condition | Donor | Receiver behavior | Main comparisons |
| --- | --- | --- | --- |
| `cross_fg` | Other model's original finishable packet | Continue an open thought until natural closure or remaining-context exhaustion | `cross`, `full`, `self_fg` |
| `self_fg` | Receiver model's own original finishable packet | Same free-generation policy | `self_early`, `full` |

The original `cross` / `self_early` conditions still produce one visible
calculation line with a 96-token work limit. `full` is the existing no-hint
receiver baseline. Both new conditions use `controlled.solve(..., "context",
packet)`, the same capacity policy and final-answer grammar as `full`.

For 78 questions, both model directions and seeds 17, 29, 43, the original
3,276 conditions become 4,212. The added 936 conditions are 468 cross-model and
468 self-model continuations. Conditions have distinct IDs and cannot overwrite
or be mistaken for the OFF measurements.

Keep the question cohort, model revisions, GPU assignment, dtype, sampling,
seed, donor selection policy and packet bytes fixed. Each OFF/FG pair references
the very same donor record. No second donor generation or external arithmetic
is used for the FG arm. Existing assisted-arithmetic results remain a separate
condition. The order is deterministic and interleaves FG with the original
conditions; it is not a randomized latency experiment.

The FG prompt uses the original question with the existing `question_prompt(3)`
answer contract, followed by an open `<think>` and the packet. It contains no
added stop instruction, `Calculation:` prefix or one-line instruction. The OFF
prompt retains its visible-calculation instructions. Thus OFF versus FG compares
these complete generation policies, not an isolated thinking toggle with
otherwise identical prompt text. FG versus `full` uses the same question prompt
and generation policy to assess the packet's benefit.

## Failure and accounting rules

- The context cap is finite. Reserve the closing-thought tokens and 64 answer
  tokens from the loaded model's context. Count only newly generated thought
  tokens as additional receiver reasoning. Prefix tokens count toward input cost.
- Natural closure with zero additional thought is valid after a nonempty packet.
  The cap is not a minimum. Exhausting the context is a retained quality failure,
  even if the independently parsed answer is correct.
- Empty or rejected packets use the no-hint FG fallback and still pay the donor
  cost. Missing/unusable donor records remain scored unavailable attempts.
- Keep all failures in the denominator. Interrupted requests are preserved as
  failures on resume; completed records are never overwritten or automatically
  retried.
- Charge the complete original donor request and verification cost plus receiver
  prefill and output. Reused donor measurements are linked explicitly, not counted
  as zero-cost generation. Reported pipeline seconds sum the recorded donor and
  receiver costs; they are not a fresh end-to-end online timing measurement.
- Audit reconstructs the exact FG prompt with the pinned receiver tokenizer,
  verifies the sampled seed and settings, context/answer reservation, actual
  output IDs, additional trace, answer grammar, independent grade and total cost.
  Pairing rejects different packets or source records.
- Reports retain original summaries and add `free_generation` with
  `matched_all_attempts` and `matched_delivered`. Each comparison uses the same
  item, seed and receiver. Delivered summaries are conditional diagnostics, not
  replacements for the all-attempt denominator. Exposure flags, failures,
  additional reasoning length and context-limit failures remain visible.
  An unflagged packet is not a human-reviewed guarantee of no answer leakage.

## Prepare a separate run

Use a separate checkout pinned to the new commit and a new results directory.
The existing run stays pinned to its original checkout and protocol. Do not
replace its source or try to resume its old protocol with the new commit.

The server uses a shared Python environment. Set `FREEGEN_CHECKOUT` to the new
pinned checkout and `FREEGEN_PYTHON` to that environment's Python executable.
Pin the import path **per command**, so an existing editable installation cannot
silently select another checkout. Check the commit and imported source first:

```bash
git -C "$FREEGEN_CHECKOUT" rev-parse HEAD
PYTHONPATH="$FREEGEN_CHECKOUT/src" "$FREEGEN_PYTHON" -c \
  'import handoff.finishable_study as study; print(study.__file__)'
```

The printed module must be under `FREEGEN_CHECKOUT/src/handoff`.

`--previous` still refers to the original verified source-run tree used to
prepare the current finishable study: `<model>/<dataset>-context/`. It is not
the current finishable results directory. Use the same value as the existing
study's preparation command.

```bash
PYTHONPATH="$FREEGEN_CHECKOUT/src" "$FREEGEN_PYTHON" -m handoff.finishable_study prepare \
  "$NEW_RUN" --previous "$ORIGINAL_VERIFIED_SOURCE_RUNS" \
  --receiver-free-generation \
  --reuse-from "$EXISTING_FINISHABLE_RUN"
```

`NEW_RUN` and `EXISTING_FINISHABLE_RUN` must be siblings. The optional
`--reuse-from` accepts the pinned e6bf3f1 release only, with identical cohort,
source protocols, settings and original condition schedule. At preparation it
freezes hashes of the records already present. Later results in a still-running
parent are not silently added to that snapshot; changed selected records cause
an error. Only unchanged legacy measurements are imported; FG requests are fresh.
Omit `--reuse-from` to generate all conditions afresh in the new run.

The feature flag is frozen in the protocol. Do not pass it again to `run`.

## Validate before a full GPU run

First run the CPU regression suite. Its mock-backed checks exercise real
condition routing, parsing, accounting and auditing without loading Qwen weights.
They cannot establish Qwen performance, memory use or actual latency.

After the current GPU experiment releases the shared lock, run a small number
of new conditions, then audit:

```bash
PYTHONPATH="$FREEGEN_CHECKOUT/src" "$FREEGEN_PYTHON" -m handoff.finishable_study run "$NEW_RUN" --limit 12
PYTHONPATH="$FREEGEN_CHECKOUT/src" "$FREEGEN_PYTHON" -m handoff.finishable_study audit "$NEW_RUN"
PYTHONPATH="$FREEGEN_CHECKOUT/src" "$FREEGEN_PYTHON" -m handoff.finishable_study status "$NEW_RUN"
```

The limit counts newly attempted conditions, including failures, and skips
imported/completed records. It leaves a resumable partial run without claiming
cohort completion. Review both receiver models, open prompts, natural termination,
actual additional tokens, token/time costs, fallback and context-limit flags.
Confirm which datasets the first 12 conditions covered; the limit does not itself
guarantee coverage when the parent snapshot is partial.

Then resume the same frozen protocol without a limit:

```bash
PYTHONPATH="$FREEGEN_CHECKOUT/src" "$FREEGEN_PYTHON" -m handoff.finishable_study run "$NEW_RUN"
PYTHONPATH="$FREEGEN_CHECKOUT/src" "$FREEGEN_PYTHON" -m handoff.finishable_study audit "$NEW_RUN"
```

Do not infer a research improvement from a canary, an incomplete set of pairs,
or selected successful/delivered examples. Compare accuracy and total inference
cost on the declared cohort and account for the three shared seeds per question.
