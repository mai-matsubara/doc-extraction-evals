# ADR-0012: A cascade that escalates whole documents on gold-free doubts

- **Status**: Accepted
- **Date**: 2026-12-17

## Context

Sending every document to a model with page images is the most accurate configuration measured so far, and also the most expensive. Most documents are simple enough that free rules read them correctly. The question is whether the model can be kept for the documents the cheaper stage cannot settle, and what that costs in errors.

## Decision

`cascade:<stage>><stage>...` runs the stages in order. A document goes to the next stage when the gold-free checks (the same ones `dex-extract` runs) find any of: a required field empty, a quote not on the page, a quote without the value, a failed consistency check, a two-way date the document does not settle, or an error from the stage. An optional field left empty is not a reason; it is common (no due date) and the final routing sends it to review anyway. The whole document moves, and the next stage's prediction replaces the previous one.

There is no threshold or score to tune, so the rule was fixed on the dev set and cannot be fitted to the held-out set.

## Alternatives considered

| Option | Why not |
|---|---|
| Escalate single fields (ask the next stage only for the fields in doubt) | Could cost less, since output tokens are about 90% of the cost; but it needs a new prompt and new measured runs, and mixing values from two stages breaks the consistency checks, which compare fields with each other. Next candidate. |
| Count an empty optional field as a reason | On the dev set, 47 of 60 documents would escalate after the rules instead of 24, for no gain in accuracy |
| Merge stages (keep the rules' accepted values, take the rest from the model) | Same check problem as field-level escalation |
| A confidence threshold | Models' self-reported confidence is uncalibrated (ADR-0005), and a threshold is a number one could tune to a test set |

## Consequences

- A cascade inherits every error of an earlier stage that passes the checks. On the dev set this is what decides the result: a text-only stage settles documents whose line-item names it got wrong, and the rules on OCR text settle documents where OCR misread a value (the quote matches the misread text, so the check passes).
- Costs and results for the dev set come from the recorded runs, with no new API calls: a stage that sends a whole document with the same prompt behaves as it did when every document was sent. Recorded costs include prompt-cache reads at the rate of a full run; a cascade makes fewer calls and may read the cache less often, so its real cost can be slightly higher (input is about a tenth of the cost).
- The runner prints an upper-bound estimate for every model stage (as if every document reached it) and needs `--yes`, as for a single model extractor.
- Batch API prices are shown as half the standard cost; each stage would be one batch, so a three-stage cascade waits for three batches in turn.

## Results

Re-scored from recorded Claude Haiku 5.5 runs, standard prices (README, Cascade). The rule above was fixed before the held-out results and was not changed after them.

| | dev, 60 documents | held-out, 30 documents |
|---|---|---|
| born-digital, all text + images | $0.00098/doc, 99.95%, 0 wrong accepted | $0.00133/doc, 99.93%, 1 wrong accepted |
| born-digital, rules > text + images | $0.00045/doc, 99.95%, 0 | $0.00108/doc, 98.0%, 7, hallucination rate 12.2% |
| scan, all page images | $0.00087/doc, 100%, 0 | $0.00126/doc, 99.78%, 1 |
| scan, rules > images | $0.00082/doc, 98.6%, 4 | $0.00115/doc, 94.6%, 5 |

- On dev, born-digital, the first consequence above cost nothing (rules > text + images accepted no wrong value); on the held-out set it decides the result. The rules settle 7 of 30 documents and those carry every difference from all-images; the checks raised no doubt about them. Six of the 7 wrong values accepted are invented line-item fields on receipts the rules settled, and on 2 of those 7 documents every check was skipped.
- The checks are the gate, and they judge a value against its quote and the sums, not a reading of a layout the rules were never written for. A cascade with this rule is not recommended for documents unlike the ones the rules were written against; sending every document to the model with page images is.
- A stricter gate (for example, escalating every document whose layout matches no rule template) is a new decision that needs a new held-out set.
