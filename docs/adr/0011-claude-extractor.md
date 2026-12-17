# ADR-0011: A Claude extractor with structured output, cost estimates and a spending guard

- **Status**: Accepted
- **Date**: 2026-12-16

## Context

The harness is meant to compare model-based extractors: a small and a large model, text versus page images, a bare versus a described schema. Model calls cost money, and every run here has a budget agreed in advance. Tests must not need a key.

## Decision

- `ClaudeExtractor` sends one request per document: the pack's instructions as a cached system prompt, the document as page text, page images, both, or the PDF, and the pack's output schema through structured outputs. Each field is three plain parameters: the value as text (empty when absent), the page (0 when absent) and the quote. Typed, nullable fields were tried first and rejected by the API: a schema may have at most 16 nullable or union parameters, and its compiled grammar has a size limit, which an invoice with line items exceeded. Values are parsed by type when scored, as for every extractor.
- The reply is parsed into the common prediction shape. Refusals, truncated replies and unparseable JSON become document errors, counted apart from wrong values, and their tokens are still costed.
- Cost per document is computed from the usage the API returns and a price table in the code, including cache reads and writes, the long-prompt price where one applies, and the batch discount.
- Before any API run, the expected cost is printed: input tokens from the free token-counting endpoint, counted with the output schema (it adds about 2.6K prompt tokens per invoice), or from the character count for text input; output tokens from a stated per-document assumption (2,000). Cache reads are priced as uncached, so the estimate is an upper bound. Runs above `--max-usd` (default 1.00) are refused, nothing is sent without `--yes`, a run stops once its actual spending passes the limit, and it stops when its first three documents all fail.
- Large runs go through the Message Batches API (`dex-claude submit` / `collect`) at half price. Results are written in the replay format, so scoring is the ordinary `dex-eval --extractor replay:...`. Every `dex-eval` run also writes its predictions in that format, so any model run can be re-scored later without calling the model again.
- Tests replay API-shaped replies recorded in `tests/fixtures/claude/`, written by hand with deliberate mistakes. They test the request, the parsing and the costing, not a model.

## Alternatives considered

| Option | Why not |
|---|---|
| Tool use to get JSON | Structured outputs guarantee schema-valid JSON without a tool loop |
| An LLM to judge extraction quality | Scoring is typed and deterministic (ADR-0003); a judge would add cost and its own errors |
| Only synchronous calls | Batches halve the price for runs that can wait |

## Consequences

- Swapping model, input mode, schema style or effort is a command-line string: `claude:haiku:text:described:low`.
- The system prompt is short, possibly below the minimum length the API caches; the usage fields will show whether caching applies.
- First run (Haiku, 60 dev documents, text): $0.057, 1,747 output tokens per document on average (thinking included), 86% of prompt tokens read from cache.
- Output limit: 8,000 tokens at first. Output grows by about 250 tokens per line item (each field repeats its quote); the longest dev documents (28–29 items) reached 7,000–8,000, and a long held-out invoice was cut off and returned nothing. Raised to 16,000 (about 60 items). It costs nothing unless used, since only generated tokens are billed, and stays under the SDK's limit for requests without streaming (about 21,000). Beyond that: streaming, or one quote per line item, which changes the prompt and needs new measurements. Splitting a document by page was not chosen: line items and totals cross pages.
