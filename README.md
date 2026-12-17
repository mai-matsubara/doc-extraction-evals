# doc-extraction-evals

Extract fields from invoices and receipts, show where each value was read, and decide which fields can be accepted automatically and which need a person, with an evaluation and a regression gate that measure those decisions.

## The problem

Teams that turn invoices, receipts and contracts into structured data with an LLM get a demo working quickly. The hard part comes after: the model occasionally fills in a due date that is not printed, takes the subtotal for the total, or cannot say where a number came from. Somebody has to decide which extracted values can go straight into the books and which need a human look, and whether the next prompt or model change makes that better or worse.

## What this does

- **`dex-extract`**: give it a PDF; it returns every field with its value, the quote it was read from, whether that quote is really on the page and contains the value, whether the amounts add up, and a decision per field: `accept` or `review`.
- **`dex-eval`**: runs an extractor over a labelled document set and scores every field.
- **`dex-gate`**: compares a candidate run with a baseline and fails when the change makes things worse, with a separate limit on invented values.
- **Task packs**: the document types, fields, consistency checks and review policy live in one YAML file (`packs/invoices/pack.yaml`). A new document family is a new pack, not new scoring code.

```bash
uv sync
uv run dex-generate                       # 60 synthetic invoices and receipts -> data/invoices-dev
uv run dex-extract data/invoices-dev/docs/inv-s7-0000.pdf --doc-type invoice
uv run dex-eval --extractor rules --run-id rules     # -> reports/runs/rules/report.md
uv run dex-eval --extractor perturbed:1 --run-id perturbed
uv run dex-gate reports/runs/rules reports/runs/perturbed   # exits 1: hallucinations rose
uv run pytest                             # offline, no API key
```

## How it is checked

Every field gets three independent judgements (ADR-0003 to ADR-0005):

1. **Value**: compared by type (amounts within a cent, dates parsed from unambiguous forms, names without case, punctuation or legal suffix). Outcomes are correct, incorrect, **omission** (printed but returned as null), **hallucination** (not printed but returned with a value) or correct_absent. Wrong values are named: another field's value, a day/month swap, unreadable format, or other.
2. **Evidence**: each value comes with `{page, quote}`. The quote must be on that page, must contain the value, and, where the exact position is known, must sit where the value is printed. No model judges any of this.
3. **Routing**: a field is accepted only if its evidence checks pass and no consistency check covering it fails (line quantity × unit price = amount, lines sum to the subtotal, subtotal − discount + shipping + tax = total). These tests use no gold labels, so the same code runs on a new document. Evaluation then reports how many fields each policy level accepts and how many accepted values are wrong.

The synthetic documents are generated from a seed with their values, pages and positions recorded, so gold labels and evidence positions are exact. Traps are tagged per document: no due date (with and without "Net 30" terms), no tax, discounts, shipping, a PO number or account number next to the invoice number, totals on page 2, day-first and month-first numeric dates, `1.234,50 €` amounts, symbol-only currencies, receipts that print only a total. Company and shop names are random word combinations and do not refer to real businesses.

## Results so far

Measured on the 60-document dev set (40 invoices in two layouts, 20 receipts). No model has been run yet.

| extractor | field accuracy | header fields | documents fully right | hallucination rate | auto-accepted | wrong but accepted |
|---|---|---|---|---|---|---|
| `rules` (same-line label patterns, free) | 96.4% | 86.9% | 63.3% | 0.0% | 93.2% | 20 of 2092 |

- The free baseline is strong on line items and totals because the synthetic PDFs have clean text layers. It fails on the second layout, where labels sit above their values: half of the invoice numbers and dates are missing. Any model-based extractor has to beat this on header fields, not on line items.
- The 20 wrong-but-accepted values are all one kind: on the second layout the baseline reads "Invoice Mossbank Systems LLC" as the vendor name. The quote is on the page and contains the right name, so no evidence check catches the extra word, and no consistency check covers names. Amount errors do not get through the same way: a wrong total breaks the arithmetic and goes to review.
- Harness self-test: the gold-reading `oracle` scores 100% with every quote found at its gold position; the `perturbed` extractor (gold with seeded mistakes) shows each routing level removing accepted errors (20 → 11 → 9 → 2) and fails the gate on its hallucination rise. Those two describe the harness, not a model.

## Decisions

| | |
|---|---|
| Packs plus a common document-set format | [ADR-0001](docs/adr/0001-task-packs.md) |
| Synthetic documents with known positions first | [ADR-0002](docs/adr/0002-synthetic-documents.md) |
| Typed comparison; omissions and hallucinations counted apart; no LLM judge | [ADR-0003](docs/adr/0003-typed-field-scoring.md) |
| Deterministic evidence checks | [ADR-0004](docs/adr/0004-deterministic-evidence-checks.md) |
| Gold-free review routing, measured | [ADR-0005](docs/adr/0005-review-routing.md) |
| One trace per document | [ADR-0006](docs/adr/0006-opentelemetry-tracing.md) |
| Baseline-relative gate with a hallucination limit | [ADR-0007](docs/adr/0007-gate-and-holdout.md) |
| Free baselines, no API in tests | [ADR-0008](docs/adr/0008-free-baselines.md) |

## Next

- Model extractors on the same harness: a small and a large model; text only vs. text plus page images; bare vs. described schema; one pass vs. classify-then-extract. Prompts are cached and runs batched; costs are recorded per document.
- Scanned and photographed variants read through local OCR (Tesseract), with OCR output stored as fixtures so CI stays offline.
- Public-data packs: receipts (CORD, CC BY 4.0) and contract clauses (CUAD, CC BY 4.0), downloaded by script and never committed.
- An MCP server exposing `extract_document` so the pipeline can be tried from a desktop client.

## Layout

```
packs/invoices/pack.yaml     task definition; expected/ holds hashes of the generated dev set
src/doc_extraction_evals/
  synth/                     generator (values -> PDF with recorded positions)
  pack.py docset.py          pack and document-set formats
  normalize.py compare.py    typed parsing and comparison
  doctext.py                 page text and glyph boxes (pypdfium2), quote search
  checks.py routing.py       consistency checks, review routing
  scoring.py                 per-field outcomes, line alignment, error categories
  extractors.py              oracle, perturbed, replay, rules
  prompting.py               output schema and instructions for model extractors
  runner.py report.py gate.py cli.py telemetry.py
fixtures/replay/             recorded predictions for replay tests (simulated)
docs/adr/                    decisions
```

Tracing: `DEX_TRACE_EXPORTER=console` prints spans; `otlp` (with `uv sync --extra otlp`) sends them to Jaeger or Langfuse via the standard `OTEL_EXPORTER_OTLP_*` variables.

## License

MIT
