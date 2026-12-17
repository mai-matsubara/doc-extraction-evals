# ADR-0008: Free baselines and no API in tests

- **Status**: Accepted
- **Date**: 2026-12-16

## Context

Model runs cost money and vary between runs. The harness must be testable and demonstrable without a key, and a model-based extractor needs something cheap to beat.

## Decision

Four extractors need no API: `oracle` (gold; must score 100%), `perturbed` (gold with seeded, labelled mistakes; tests scoring, routing and the gate), `replay` (predictions recorded earlier; re-scores model runs and covers model-shaped output in tests) and `rules` (same-line label patterns over the text layer; a real baseline). Reports for gold-reading extractors say that their numbers describe the harness, not a model.

## Alternatives considered

| Option | Why not |
|---|---|
| Mock the model client in tests | Tests the mock; replaying recorded predictions tests the real scoring path |
| No baseline | A model result without a free baseline cannot show what the model adds |

## Consequences

- CI runs everything offline.
- The rules baseline is pinned in a test, so scorer changes that move it are visible.
- Revisit when model extractors land: their recorded predictions become replay fixtures.
