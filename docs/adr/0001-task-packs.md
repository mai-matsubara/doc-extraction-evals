# ADR-0001: Describe each extraction task as a pack; keep documents in a common set format

- **Status**: Accepted
- **Date**: 2026-12-16

## Context

Invoices, receipts, contract clauses and any new document family differ in fields, types and the rules that tie fields together, but not in how extraction should be scored, checked and gated. If the task is spread through the code, every new document family means touching the scorer, the report and the gate.

## Decision

A task is a folder under `packs/` with one `pack.yaml`: document types, fields (type, description, required), line items, consistency checks, document source and the review-routing policy. Documents live in a separate *document set* folder (`manifest.jsonl`, `docs/`, `gold/`) that synthetic generators and dataset adapters both write.

## Alternatives considered

| Option | Why not |
|---|---|
| One Python module per task | Fields and checks become code; a new task needs a code review of scoring paths |
| JSON Schema as the only task description | Has no place for consistency checks, routing policy or comparison types such as money vs. id |
| Read public datasets in their native formats | Every scorer path would branch on the source |

## Consequences

- A new task is a YAML file plus, if needed, a generator or adapter that writes a document set.
- Field types are a closed list (name, id, text, date, money, number, currency, enum, bool). A task that needs a new type needs code in `compare.py`.
- Held-out sets can live outside the repository in the same format.
- Revisit if a task needs nested structures deeper than header fields plus one list of line items.
