# ADR-0002: Start from synthetic documents whose values and positions are known

- **Status**: Accepted
- **Date**: 2026-12-16

## Context

Annotated public datasets have label noise, rarely mark fields that are *absent*, and their licences vary. To test "does the pipeline say null when a field is not printed" and "is the quoted evidence where the value is", the gold must be exact.

## Decision

Generate invoices and receipts from a seed with reportlab. Values are chosen first and rendered second; the renderer records the page, the printed string and its bounding box for every value. Traps are written into the generator and tagged on each document: missing due dates (with and without payment terms), missing tax, discounts, shipping, purchase-order and account numbers next to the invoice number, totals on page 2, day-first and month-first numeric dates, European number format, symbol-only currency, upper-case customer names, receipts with only a total.

## Alternatives considered

| Option | Why not |
|---|---|
| Public datasets only | Positions and absent fields are not exact; licences need case-by-case checks |
| Hand-made documents | Slow, and every edit needs re-labelling |
| Synthetic only, forever | A pipeline can overfit clean templates; synthetic results alone do not show real-world accuracy |

## Consequences

- Gold is exact and the generator is tested against its own output (every gold quote is found at its box).
- Clean text layers make the synthetic set easy for text-based extractors: the rules baseline already reaches 96% field accuracy. The synthetic set is for testing the harness and the absent-field behaviour, not for ranking models on realism. Public receipts and contract clauses are added as separate packs.
- Documents are seeded per index, so growing a split does not change existing documents. A hash of every document and gold file is committed (`packs/*/expected/`), so a generator change is never silent.
- Revisit when scanned or photographed variants are added (rendered images with noise, read through OCR).
