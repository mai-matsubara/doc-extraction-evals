# ADR-0003: Score fields by type, and count omissions and hallucinations separately

- **Status**: Accepted
- **Date**: 2026-12-16

## Context

String equality marks "1.234,50 €" vs. 1234.5 or "Kestrel Optics LLC" vs. "KESTREL OPTICS" as wrong, and a single accuracy number hides the two costly failures in extraction: leaving out a printed value, and inventing a value that is not printed.

## Decision

Each field type has one parser and one comparison (`normalize.py`, `compare.py`): money within a cent and sign-insensitive, numbers within a relative tolerance, dates parsed from unambiguous forms only, names without case, punctuation or a trailing legal suffix, ids without whitespace. Each field gets one outcome: correct, incorrect, omission, hallucination or correct_absent. Incorrect values get a category: field_confusion (the value of another field), day_month_swap, format_error, wrong_value. Line items are aligned to gold lines by their key field before scoring. No LLM judge.

## Alternatives considered

| Option | Why not |
|---|---|
| Exact string match | Penalises formatting, not extraction |
| LLM judge for fuzzy fields | Adds cost and its own error rate to every run; names and amounts do not need it |
| Accept ambiguous numeric dates in predictions | The schema asks for YYYY-MM-DD; an ambiguous answer cannot be counted as right |

## Consequences

- Reports show accuracy alongside omission and hallucination rates, by field, document type and trap tag.
- Field accuracy is dominated by line items in long invoices; the report also shows header-field accuracy and the share of documents with every field right.
- Revisit for free-text fields (contract clauses), which need span overlap rather than value equality.
