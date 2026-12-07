# Online detection, offline judgment

The online run (GPU, e.g. Vast.ai) generates text and runs the v6 exposure detector. It never decides exposure.
The offline step judges each detector candidate and computes the conditional accuracy.

## What every record carries (`runner.py`)

| Field | Records |
|---|---|
| `gold`, `kind` (`choice` / `integer` / `number` / …) | all records |
| `direction` (`provider->receiver`, `None` for solo) | all records |
| `condition`, `provider`, `receiver`, `ratio` (offline), `budget` (online), `seed` | all records |
| `prefix` with the full `text` and `token_ids` of the transferred trace, unabridged | `handoff`, `self`, `online_handoff` |
| `trace` with the full donor trace | solo `solo_on` records |
| `donor_generation` | `online_handoff` records |
| `evaluation.answer`, `evaluation.correct` (the receiver's final answer and correctness) | all records |
| `exposure`: the full detector output (see below) | transferred-trace records |

The `exposure` field holds:

- `detector_version` (6), `status`
- `gold_surface_match`, `gold_selection_candidate`
- an `evidence[]` list, each entry with `pattern`, `value`, `start_char`, `end_char`, `text`, `matches_gold` and `strength`

`exposure` is now written for every prompt version. Before this change it was written only when `prompt_version >= 2`. Records without a transferred prefix (solo records, and `invalid_source` records whose prefix could not be cut) have no `exposure` field.

## Steps

```bash
python -m handoff.cli export-candidates RUN_DIR            # -> RUN_DIR/exposure_candidates.jsonl
# fill in "judgment" (exposed | not_exposed | ambiguous) and "judgment_note"
python -m handoff.cli conditional-accuracy RUN_DIR --judgments judged.jsonl
```

### Candidate file

A record becomes a candidate when it has `gold_surface_match` or `gold_selection_candidate`.

Each candidate line holds:

- **Record location:** `candidate_id` (the record digest) and `record_path`.
- **Condition:** `item_id`, condition, direction, ratio or budget, and seed.
- **Item:** `gold`, `kind`, and `question`.
- **Receiver outcome:** `receiver_answer` and `receiver_correct`.
- **Detector fields:** `detector_version` and `exposure_source`. The source is `record`, or `recomputed_v6` for older records.
- **Class:** `candidate_class` is `selection_candidate` or `mention_only`. A mention alone is never treated as exposure.
- **Evidence:** every entry, plus `context_before` and `context_after`. Together they cover the sentence that contains the span and one sentence on each side, capped at 800 characters.
- **Prefix:** the full `prefix_text`.
- **Judgment:** `judgment` and `judgment_note`, both left `null`.

The exporter judges nothing. Mention-only candidates still need a judgment. Mark unclear cases `ambiguous`; they are listed separately and are never treated as confirmed exposure.

### `conditional_accuracy.json`

The output has one row per group (dataset, condition, provider, receiver, ratio, budget). Each group has its own denominator and its own exclusion set.

**Primary result:** `conditional_accuracy` is P(correct | not judged `exposed`). `invalid_source` records stay in the denominator as incorrect, the same as in the primary accuracy.

**Sensitivity result:** `conditional_accuracy_excluding_ambiguous` also removes the `ambiguous` records.

**Pending judgments:** while any candidate in a group is unjudged, `exclusion_set` is `pending_judgment` and the conditional accuracy is `null`.

**Solo groups:** `exposure_applicable` is false and `exclusion_set` is `structurally_empty_no_transferred_trace`. Their conditional accuracy is `null`. That is deliberate: solo rows have no exposure flag, so their exclusion set is empty by construction. Their `accuracy_all` is not a conditional accuracy.

`summarize` still reports `accuracy_excluding_gold_surface_match`. That figure is a surface-match filter, which counts mentions too. It is not judged exposure.
