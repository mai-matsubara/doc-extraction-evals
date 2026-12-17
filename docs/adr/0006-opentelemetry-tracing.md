# ADR-0006: One OpenTelemetry trace per document

- **Status**: Accepted
- **Date**: 2026-12-16

## Context

When a field is wrong, the useful question is which stage went wrong: text extraction, the extractor, or scoring. Cost and latency also need to be attributed per document.

## Decision

Each document is one trace (`extract_document`) with child spans `read_text`, `extract` and `score`. The extract span carries GenAI token attributes. Every result row stores the trace id. The exporter is chosen by `DEX_TRACE_EXPORTER` (none, console, otlp); OTLP needs the optional `otlp` extra.

## Alternatives considered

| Option | Why not |
|---|---|
| Plain logs | No parent/child timing, harder to open one bad document |
| A vendor SDK | Ties the project to one viewer; OTLP reaches Jaeger and Langfuse alike |

## Consequences

- Tests use an in-memory exporter, set once per process.
- Revisit when model extractors add their own client spans (they should nest under `extract`).
