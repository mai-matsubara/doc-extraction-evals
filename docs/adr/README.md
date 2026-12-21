# Architecture Decision Records

One file per decision that shaped the project. Format: `0000-template.md`.

| ADR | Decision | Status |
|---|---|---|
| [0001](0001-task-packs.md) | Describe each extraction task as a pack; keep documents in a common set format | Accepted |
| [0002](0002-synthetic-documents.md) | Start from synthetic documents whose values and positions are known | Accepted |
| [0003](0003-typed-field-scoring.md) | Score fields by type; count omissions and hallucinations separately | Accepted |
| [0004](0004-deterministic-evidence-checks.md) | Check evidence deterministically: quote found, value in quote, position | Accepted |
| [0005](0005-review-routing.md) | Route fields to human review with gold-free tests, and measure the routing | Accepted |
| [0006](0006-opentelemetry-tracing.md) | One OpenTelemetry trace per document | Accepted |
| [0007](0007-gate-and-holdout.md) | A baseline-relative regression gate with its own limit on hallucinations | Accepted |
| [0008](0008-free-baselines.md) | Free baselines and no API in tests | Accepted |
| [0009](0009-scans-and-ocr.md) | Scan-like copies, and OCR output stored as text | Accepted |
| [0010](0010-public-data-importers.md) | Public data through importers, never committed | Accepted |
| [0011](0011-claude-extractor.md) | A Claude extractor with structured output, cost estimates and a spending guard | Accepted |
| [0012](0012-cascade.md) | A cascade that escalates whole documents on gold-free doubts | Accepted |
| [0013](0013-clause-retrieval.md) | Clause retrieval measured on its own: page-bound chunks, BM25, overlap with marked passages | Accepted |
