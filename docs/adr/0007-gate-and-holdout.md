# ADR-0007: A baseline-relative regression gate with its own limit on hallucinations

- **Status**: Accepted
- **Date**: 2026-12-16

## Context

Prompt, schema and model changes can raise overall accuracy while inventing more values for absent fields, which is the failure a reviewer is least likely to notice.

## Decision

`dex-gate` compares a candidate run with a baseline run on the fields both contain and fails on: a rise in hallucination rate above 1 point, an accuracy drop above 2 points, more than 5 newly wrong fields, a drop in grounded quotes above 5 points, or any errored candidate document (re-run instead of scoring). Limits are loose until repeated model runs show how much results move between identical runs. Development uses the dev split; a held-out split is generated with a different seed outside the repository and run once per decision.

## Alternatives considered

| Option | Why not |
|---|---|
| Absolute accuracy floor only | Says nothing about what changed |
| One combined score | A hallucination increase can hide behind an accuracy gain |

## Consequences

- The perturbed oracle (gold with seeded mistakes) demonstrates a failing gate without an API.
- Revisit thresholds after at least three repeated runs of the same model configuration.
