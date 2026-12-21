# doc-extraction-evals

Extract fields from invoices and receipts, show where each value was read, and decide which fields can be accepted automatically and which need a person, with an evaluation and a regression gate that measure those decisions.

![How it works: a document goes to an extractor that returns each value with its page and quote; deterministic checks test that the quote is on the page, contains the value, that the amounts add up and that two-way dates are settled; each field is accepted or sent to review. On labelled documents, every field is scored, the routing is scored by how many wrong values it accepted, and a regression gate compares changes with a baseline.](docs/img/pipeline.svg)

**[Slides: the design and the measured results in nine pages](https://mai-matsubara.github.io/slides/doc-extraction-evals/)**

**Results at a glance** (Claude Haiku 5.5; full tables under [Results so far](#results-so-far)):

| | rules baseline | Haiku, text | Haiku, text + page images | Haiku, scan page images |
|---|---|---|---|---|
| dev set, 60 documents: field accuracy | 96.4% | 99.5% | 99.95% | 100% |
| dev set: wrong values accepted without review | 20 | 4 | 0 | 0 |
| held-out set, 30 documents by another author: field accuracy | 40.5% | 99.78% | 99.93% | 99.78% |
| held-out set: wrong values accepted without review | 19 | 1 | 1 | 1 |
| invented values (hallucination rate), all sets | 0% on dev, 18.9% on held-out | 0% | 0% | 0% |

- A model reading the page image beside the text gets nearly every field right, and the checks let at most one wrong value through per 30–60 documents. The hand-written rules fit the dev layouts and fall apart on new ones.
- On scans, giving the model the page image works far better than giving it Tesseract's text (dev: 100% vs. 90.0% accuracy, 0 vs. 30 wrong values accepted).
- Running the free rules first and sending only the documents the checks doubt to Haiku (a [cascade](#cascade-rules-first-haiku-only-where-the-checks-doubt)) matched all-images accuracy at 46% of the cost on dev. On the held-out set it cost 81% as much and let 7 wrong values through instead of 1: documents the rules read wrongly raised no doubt and never reached the model.
- Each model run on 60 documents cost $0.05–0.06. Every number here can be re-scored offline from the recorded predictions in `fixtures/replay/`.

## The problem

Teams that turn invoices, receipts and contracts into structured data with an LLM get a demo working quickly. The hard part comes after: the model occasionally fills in a due date that is not printed, takes the subtotal for the total, or cannot say where a number came from. Somebody has to decide which extracted values can go straight into the books and which need a human look, and whether the next prompt or model change makes that better or worse.

## What this does

- **`dex-extract`**: give it a PDF; it returns every field with its value, the quote it was read from, whether that quote is really on the page and contains the value, whether the amounts add up, and a decision per field: `accept` or `review`.
- **`dex-eval`**: runs an extractor over a labelled document set and scores every field.
- **`dex-gate`**: compares a candidate run with a baseline and fails when the change makes things worse, with a separate limit on invented values.
- **`dex-claude`** and `--extractor claude:...`: a Claude-based extractor (text, page images or PDF in; schema-checked JSON out), with the expected cost printed before every run, a spending limit, and half-price batch runs.
- **`dex-retrieve`**: finds each CUAD clause type in a contract with BM25 over page-bound chunks and scores the ranking against the passages lawyers marked (recall@k, MRR, coverage). No model, no API key; the first stage of explaining contract clauses, measured on its own.
- **Task packs**: the document types, fields, consistency checks and review policy live in one YAML file. Three packs so far: synthetic invoices and receipts, photographed receipts (CORD) and contract clauses (CUAD). A new document family is a new pack, not new scoring code.
- **Scans and OCR**: any synthetic set can be turned into a scan-like copy with identical labels; page text then comes from Tesseract, cached so runs repeat exactly.

### Quickstart (no API key needed)

Needs Python 3.12 and [uv](https://docs.astral.sh/uv/); under a minute on a laptop.

```bash
uv sync
uv run dex-generate                       # 60 synthetic invoices and receipts -> data/invoices-dev
uv run dex-extract data/invoices-dev/docs/inv-s7-0000.pdf --doc-type invoice
uv run dex-eval --extractor rules --run-id rules     # -> reports/runs/rules/report.md
uv run dex-eval --extractor perturbed:1 --run-id perturbed
uv run dex-gate reports/runs/rules reports/runs/perturbed   # exits 1: hallucinations rose
uv run pytest                             # offline, no API key

# re-score a recorded Haiku run (text + page images) without calling the API
uv run dex-eval --extractor replay:fixtures/replay/haiku-5-5-text-images-dev.jsonl --run-id haiku-replay

# a model run without --yes only prints the expected cost (from character counts) and stops
uv run dex-eval --extractor claude:haiku:text --run-id haiku-text

# scans and OCR (needs the tesseract binary, e.g. `brew install tesseract`)
uv run dex-generate --scan                # also writes data/invoices-dev-scan (image-only PDFs)
uv run dex-eval --docset data/invoices-dev-scan --text-source ocr --extractor rules --run-id rules-scan
```

### With an API key or downloaded data

```bash
# set ANTHROPIC_API_KEY (for example in .env, which git ignores), then:
uv run --env-file .env dex-claude estimate --extractor claude:haiku:images --count   # exact input tokens (free)
uv run --env-file .env dex-eval --extractor claude:haiku:text --run-id haiku-text --max-usd 0.10 --yes

# public datasets, downloaded from their publishers (see Data and license)
uv run dex-import cord --src <downloaded CORD folder> --out data/cord --limit 50
uv run dex-import cuad --src <downloaded CUAD_v1.json> --out data/cuad --limit 20 --max-pages 15
uv run dex-retrieve --src <downloaded CUAD_v1.json> --run-id retrieval-cuad-all   # free, about 20 s
```

## How it is checked

Every field gets three independent judgements (ADR-0003 to ADR-0005):

1. **Value**: compared by type (amounts within a cent, dates parsed from unambiguous forms, names without case, punctuation or legal suffix). Outcomes are correct, incorrect, **omission** (printed but returned as null), **hallucination** (not printed but returned with a value) or correct_absent. Wrong values are named: another field's value, a day/month swap, unreadable format, or other.
2. **Evidence**: each value comes with `{page, quote}`. The quote must be on that page, must contain the value, and, where the exact position is known, must sit where the value is printed. No model judges any of this.
3. **Routing**: a field is accepted only if its evidence checks pass, no consistency check covering it fails (line quantity × unit price = amount, lines sum to the subtotal, subtotal − discount + shipping + tax = total), and, for a numeric date that reads two ways (`05/01/2026`), the document's other dates show which order it uses and the value follows it. These tests use no gold labels, so the same code runs on a new document. Evaluation then reports how many fields each policy level accepts and how many accepted values are wrong.

The synthetic documents are generated from a seed with their values, pages and positions recorded, so gold labels and evidence positions are exact. Traps are tagged per document: no due date (with and without "Net 30" terms), no tax, discounts, shipping, a PO number or account number next to the invoice number, totals on page 2, day-first and month-first numeric dates, `1.234,50 €` amounts, symbol-only currencies, receipts that print only a total. Company and shop names are random word combinations and do not refer to real businesses.

## Results so far

Measured on the 60-document dev set (40 invoices in two layouts, 20 receipts), as born-digital PDFs and as scan-like copies read with Tesseract 5.5.5.

| extractor | input | field accuracy | header fields | documents fully right | auto-accepted | accepted and right | wrong but accepted |
|---|---|---|---|---|---|---|---|
| `rules` (same-line label patterns, free) | text layer | 96.4% | 86.9% | 63.3% | 93.1% | 99.0% | 20 |
| `rules` | scan + OCR | 63.0% | 77.2% | 3.3% | 52.7% | 94.6% | 60 |
| `claude:haiku:text` (Claude Haiku 5.5, effort low, described schema) | text layer | 99.5% | 99.5% | 88.3% | 95.5% | 99.8% | 4 |
| `claude:haiku:text+images` | text layer + page images | 99.95% | 99.8% | 98.3% | 95.7% | 100% | 0 |
| `claude:haiku:text` | scan + OCR text | 90.0% | 96.4% | 46.7% | 82.5% | 98.3% | 30 |
| `claude:haiku:images` | scan page images (evidence checked against OCR text) | 100% | 100% | 100% | 90.5% | 100% | 0 |

No run invented a value on a header field; the only hallucinations are the rules baseline's on OCR line items. Costs: text $0.057, text + images $0.059, scan + OCR text $0.062, scan images $0.052 (60 documents each, Haiku 5.5, no batch).

- Page images settle what text alone leaves open. With the page beside the text, all twelve "Design revision round" items were read correctly, including the four where the text-only run had joined the quantity to the name; the one remaining wrong field is the two-way receipt date, which the date rule sends to review.
- On scans, images beat Tesseract's text: 100% vs. 90.0% accuracy, and no wrong value accepted vs. 30. With OCR text the model inherits split and merged table rows (most errors are line-item fields; one document ran out of output tokens); with the image it reads the table itself. The price is review volume: its quotes are what the page says, while the evidence checks compare them with the OCR text, and with exact matching 5.8% of quotes were not found and went to review (auto-accept 88.2% vs. 95.7% on born-digital PDFs).
- Loose quote matching recovers part of that without letting errors through. When the exact match fails, only letters and digits are compared: the digits must be identical and grouped into the same numbers, and at most 10% of the characters may differ (OCR turns `1 x Croissant` into `1 x—Croissant:`). On the scan-image run it finds 48 of the 116 quotes, all for correct values, and auto-accept rises from 88.2% to 90.5%; the remaining 68 mostly have a digit misread by OCR (`4,558.33` for `4,558.23`), which no text check can confirm, so they stay in review. Re-scored from the recorded runs: wrong-but-accepted is unchanged in every run (4, 0, 30, 0 for Haiku; 20 and 60 for the rules baseline; 0 for the perturbed self-test), and accuracy cannot change because matching affects routing only. As a stress test, each exactly found quote was altered once: with one digit changed, 0 of 1,194 still matched loosely; with one word replaced, 0 of 712 (a 20% tolerance let 117 of those 712 through, which is why it is 10%).

The first (text-only) Haiku run cost $0.057 for 60 documents ($0.00094 each; 92% of it output tokens) with a median of 4.3 s per document.

- Haiku fixes what the baseline cannot read: labels above values on the second layout, names with a prefix, day-first dates. Of its 10 wrong fields, 5 passed the evidence and consistency checks. Four are one item whose name ends in a word followed by the quantity column ("Design revision round 5 357.49 1,787.45"): in text alone the "5" could belong to the name, and the model joined it (its quantity was right). Page images fixed all four (below). The fifth is a receipt date printed as `05/01/2026` that it read day-first.
- That date led to a routing rule, measured on the recorded run without new model calls: a numeric date that reads two ways is accepted only when the document's other dates show its order (a date with a day above 12) and the value follows it. Haiku's predictions held 7 such dates; 5 were settled by the document and stay accepted, 2 go to review (the wrong one and a correct one on a receipt with no other date). Wrong-but-accepted fields fall from 5 to 4 for 2 extra fields reviewed; the rules baseline loses 2 accepted fields and no errors; on the perturbed self-test both seeded day/month swaps are now caught.
- The first two attempts failed before any tokens were generated (no cost): structured outputs limit a schema to 16 nullable or union parameters and cap the compiled grammar size, and an invoice with line items exceeded both. Every field is now three plain parameters (value as text, page, quote), parsed by type when scored (ADR-0011). Runs now stop after three failed documents in a row at the start, and the cost estimate counts the schema's prompt tokens, which matched the measured prompt size exactly.

- The free baseline is strong on line items and totals because the synthetic PDFs have clean text layers. It fails on the second layout, where labels sit above their values: half of the invoice numbers and dates are missing. Any model-based extractor has to beat this on header fields, not on line items.
- The 20 wrong-but-accepted values are all one kind: on the second layout the baseline reads "Invoice Mossbank Systems LLC" as the vendor name. The quote is on the page and contains the right name, so no evidence check catches the extra word, and no consistency check covers names. Amount errors do not get through the same way: a wrong total breaks the arithmetic and goes to review.
- On the scans, OCR noise (a tilted page, specks read as punctuation, wrapped table rows) cuts the baseline's accuracy by a third and triples the wrong-but-accepted values: the routing still sends about half of the fields to review, but what it accepts is right 94.6% of the time instead of 99.0%. This is the gap a model reading page images has to close.
- Harness self-test: the gold-reading `oracle` scores 100% with every quote found at its gold position; the `perturbed` extractor (gold with seeded mistakes) shows each routing level removing accepted errors (20 → 11 → 9 → 2 → 0) and fails the gate on its hallucination rise. Those two describe the harness, not a model.

### Held-out set

Everything above was built and tuned on the dev set, so it can flatter the method. A held-out set was written separately: 30 invoices and receipts (1,357 fields) plus scan-like copies, generated by a different author who had not seen this code or the dev documents. The pipeline at commit `286527a` was run on it once, with every extractor; the documents stay outside this repository so that they remain unseen. Total cost $0.160. One run was repeated after a fix (below).

| extractor | input | field accuracy | header fields | hallucination rate | auto-accepted | wrong but accepted |
|---|---|---|---|---|---|---|
| `rules` | text layer | 40.5% | 73.4% | 18.9% | 36.5% | 19 |
| `claude:haiku:text` (output limit 16,000, re-run at `4ed16dd`) | text layer | 99.78% | 99.31% | 0% | 93.9% | 1 |
| `claude:haiku:text+images` | text layer + page images | 99.93% | 100% | 0% | 94.3% | 1 |
| `rules` | scan + OCR | 22.6% | 63.5% | 24.6% | 18.2% | 57 |
| `claude:haiku:text` | scan + OCR text | 83.6% | 95.9% | 0% | 75.5% | 34 |
| `claude:haiku:images` | scan page images | 99.78% | 99.3% | 0% | 81.1% | 1 |

- The rules baseline was written against the dev layouts and does not transfer: on documents laid out by someone else its accuracy falls from 96.4% to 40.5%, and it starts inventing values (18.9%). It is a floor for comparison, not a method.
- The model runs hold up. With page images, accuracy stays at 99.8–99.9% and one wrong value per run gets through review; no run invented a value. The ranking of inputs is the same as on dev: text + page images best on born-digital PDFs, page images over OCR text on scans.
- In the first run the text-only extractor lost one document whole: a long two-page invoice reached the output limit (8,000 tokens) and returned nothing, so its 131 fields counted as omissions (90.5% accuracy, 97.2% header fields, 84.8% auto-accepted). Output grows by about 250 tokens per line item because each field carries its quote, so the limit was raised to 16,000 (about 60 items, still within the SDK's limit for requests without streaming). Only the limit changed; the prompt and schema are the same. That one run was repeated once at `4ed16dd` ($0.043): all 30 documents completed, none was cut off, and accepted fields were right 99.92% of the time. The table shows the re-run.
- Dates whose day/month order the document does not settle went to review in all three model runs; the values were right, so this is the date rule costing review time, not catching errors.

### Cascade: rules first, Haiku only where the checks doubt

`--extractor "cascade:rules>claude:haiku:text-images"` runs the free rules first and sends a document on only when the gold-free checks doubt it: a required field empty, a quote not on the page or without the value, a failed sum, a two-way date the document does not settle, or an error ([ADR-0012](docs/adr/0012-cascade.md)). An empty optional field is not a reason, and there is no threshold to tune. Every number below is re-scored from the recorded runs above, with no new API calls; cost per document is at standard prices (Batch API: half). The rule was fixed on the dev set and was not changed after the held-out results.

![Four panels, cost per document against wrong values accepted without review. Dev, born-digital: the cascade rules then text plus images matches all-images (0 wrong) at under half the cost. Held-out, born-digital: both cascades let 7 wrong values through against 1 for all-images. Scans: the cascades are worse than all-images on both sets.](docs/img/cost-vs-errors.svg)

| input | configuration | dev: $/doc | dev: accuracy | dev: wrong accepted | held-out: $/doc | held-out: accuracy | held-out: wrong accepted | held-out: hallucination rate |
|---|---|---|---|---|---|---|---|---|
| born-digital | rules only | $0 | 96.4% | 20 | $0 | 40.5% | 19 | 18.9% |
| born-digital | all Haiku, text + images | $0.00098 | 99.95% | 0 | $0.00133 | 99.93% | 1 | 0% |
| born-digital | cascade: rules > text + images | $0.00045 | 99.95% | 0 | $0.00108 | 98.0% | 7 | 12.2% |
| born-digital | cascade: rules > text > text + images | $0.00049 | 99.7% | 3 | $0.00162 | 98.0% | 7 | 12.2% |
| scan | rules only, OCR text | $0 | 63.0% | 60 | $0 | 22.6% | 57 | 24.6% |
| scan | all Haiku, page images | $0.00087 | 100% | 0 | $0.00126 | 99.78% | 1 | 0% |
| scan | cascade: rules > images | $0.00082 | 98.6% | 4 | $0.00115 | 94.6% | 5 | 0% |
| scan | cascade: rules > OCR text > images | $0.00145 | 97.6% | 15 | $0.00217 | 92.3% | 11 | 0% |

Documents settled by the rules: 36 of 60 on dev, 7 of 30 on held-out (born-digital); 7 of 60 and 4 of 30 on scans.

Review load on held-out (rules > text + images): 98 of 1,363 fields go to a person, 48 in the 12 documents no stage settled and 50 empty optional fields in settled documents.

- **On dev, born-digital PDFs**, the rules settle 36 documents correctly enough that rules > text + images matches all-images (99.95%, 0 wrong accepted) at 46% of the cost. Putting a text-only stage in between saves nothing and keeps 3 wrong line-item names that pass every check.
- **On the held-out set the result reverses.** The rules settle only 7 of 30 documents, so the cascade still costs 81% of all-images, and those 7 documents carry all of the difference: 98.0% accuracy instead of 99.93%, 7 wrong values accepted instead of 1, and a 12.2% hallucination rate instead of 0%. Every other document ends with the same text + images prediction as the all-images run. Of the 7 wrong values accepted, 6 are invented line-item fields (description, quantity and amount, 2 each) on receipts the rules settled; the seventh is the one the all-images run also accepts. On 2 of the 7 documents the rules settled, every check was skipped. The two born-digital cascades score the same on held-out because they differ in no field: the documents the text stage settled were read the same as by text + images.
- **Why the checks miss them.** The checks were built to decide whether to trust a value that is on the page, not whether a whole document needs a better reader. A quote check passes whenever the rules quote a real line, even the wrong line for the field; the sums cover amounts only. On the dev set, 464 of the 1,127 values in the documents the rules settled are not covered by any sum (names, invoice numbers, dates, currencies, item descriptions), and a receipt whose subtotal is left empty has no sum check at all. On scans the same gap shows up as OCR misreadings: the quote matches the misread text, so the check passes. On the held-out scans, 4 of the 5 wrong values accepted by rules > images are vendor, customer or merchant names the rules read from OCR text, a field no sum covers.
- **On scans a cascade does not pay** on either set: rules > images saves 6–9% and accepts 4–5 wrong values against 0–1 for all images; going through OCR text first costs more than all-images and accepts more errors.
- The practical reading: a cheap first stage is only as safe as the checks behind it, and these checks were not written to judge a layout the rules have never seen. On documents like the held-out set, send everything to the model with page images.

### Clause retrieval on CUAD contracts

Before a model explains what a clause means for the reader, it has to be given the clause. `dex-retrieve` measures that step alone, so that later a wrong explanation can be told apart from a clause that was never found ([ADR-0013](docs/adr/0013-clause-retrieval.md)). Each contract's printed text (the same pages `dex-import` lays out) is cut into chunks that never cross a page, keep paragraphs whole when they fit and stay under 800 characters; each chunk has a page and a character range. One BM25 query per CUAD category (its name and a short description, versioned in `packs/cuad/retrieval_queries.yaml`) ranks the chunks of each contract. A chunk counts when it overlaps a marked passage. Contracts without the clause are left out of the means and counted apart; for them the top-1 score is only checked for how well it separates "absent" from "present" (AUROC), with no threshold chosen.

Measured on all 510 contracts of CUAD v1 (44,529 chunks; 6,702 contract × category pairs with the clause, 14,208 without), queries v1, no model, output identical between runs:

| | @1 | @3 | @5 | @10 |
|---|---|---|---|---|
| hit@k: a chunk with the clause in the top k | 47.2% | 65.2% | 73.0% | 82.2% |
| same, random order of the same chunks (exact expectation) | 3.4% | 9.7% | 15.2% | 26.9% |
| recall@k: share of marked passages reached | 37.7% | 57.4% | 66.4% | 76.9% |
| coverage@k: share of marked characters inside the top k | 34.8% | 54.6% | 63.9% | 74.7% |

- MRR 0.590. Means over all pairs; per category (`summary.md` and `summary.json` in the run folder) the spread is wide: a chunk with the clause is ranked first for Anti-Assignment in 93.6% of the contracts that have one, Governing Law 92.2%, Insurance 91.0%. Hardest at hit@5: Volume Restriction 18.3%, Document Name 23.1%, Parties 33.8%; a title or a list of parties shares few words with any description, and BM25 has no notion of "near the top of the first page".
- In 17.8% of the pairs with the clause, none of it is in the top 10. An explanation step fed the top 5 would start without the clause in 27.0% of them; those are retrieval failures and will be counted as such, not as explanation errors.
- The top-1 score alone separates "has the clause" from "does not" only partly: AUROC 0.82 averaged over categories, 0.74 when all pairs are pooled (raw BM25 scores grow with contract length, so a pooled threshold would not carry over).
- On the 20 imported contracts (`--docset data/cuad`, up to 5 pages, median 16.5 chunks): hit@5 84.4% against 37.9% for a random order, MRR 0.618. With so few chunks the top 10 is most of a contract, so the 510-contract run is the one to read.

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
| Scan-like copies; OCR output cached as text | [ADR-0009](docs/adr/0009-scans-and-ocr.md) |
| Public data through importers, never committed | [ADR-0010](docs/adr/0010-public-data-importers.md) |
| Claude extractor: structured output, cost estimate, spending guard, batches | [ADR-0011](docs/adr/0011-claude-extractor.md) |
| Cascade that escalates whole documents on gold-free doubts | [ADR-0012](docs/adr/0012-cascade.md) |
| Clause retrieval measured on its own: page-bound chunks, BM25, overlap with marked passages | [ADR-0013](docs/adr/0013-clause-retrieval.md) |

## Next

- If invoices longer than about 60 line items matter, stream the response or give each line item one quote instead of one per field. (The held-out re-run with the 16,000-token limit is done: no document cut off.)
- A larger model where Haiku still errs, each run with its cost estimated first (estimates are upper bounds; the four dev runs cost 62–79% of them).
- For quotes whose digits OCR misread, a second text source (another OCR engine, or the model's own page transcription checked by a different route) instead of review.
- Model runs on CORD receipts (30 test receipts imported) and CUAD clauses (20 contracts of up to 5 pages imported). Expected cost with Haiku: about $0.02 and $0.03. The importers are checked against the real files: the gold-reading oracle scores 100% on both, with 98.5% (CORD) and 100% (CUAD) of gold quotes found in the page text.
- Explaining the retrieved CUAD clauses: the model is given the top-ranked chunks and explains what the clause means for the reader, quoting where it read it. Scored with the quote check, a per-point pass/fail rubric and pairwise comparison by an LLM judge, with the judge checked against a small set of human labels first. Retrieval misses stay counted as retrieval failures, not explanation errors.
- A cascade gate that does not trust the rules on a layout they were not written for (for example, escalate every document whose layout matches no rule template), measured on a new held-out set, since this one has now informed the idea.
- One pass vs. classify-then-extract.
- An MCP server exposing `extract_document` so the pipeline can be tried from a desktop client.

## Layout

```
packs/invoices/pack.yaml     synthetic task; expected/ holds hashes of the generated dev set
packs/cord/ packs/cuad/      public-data tasks (source, license, citation; data not included)
src/doc_extraction_evals/
  synth/                     generator (values -> PDF with recorded positions), scan-like copies
  public/                    importers for downloaded public data (dex-import)
  ocr.py                     Tesseract TSV -> page text with boxes, cached per page
  claude.py claude_cli.py    Claude extractor, cost estimates, batches (dex-claude)
  pack.py docset.py          pack and document-set formats
  normalize.py compare.py    typed parsing and comparison
  doctext.py                 page text and glyph boxes (pypdfium2), quote search
  checks.py routing.py       consistency checks, review routing
  scoring.py                 per-field outcomes, line alignment, error categories
  extractors.py              oracle, perturbed, replay, rules
  cascade.py                 cheapest stage first, escalate documents the checks doubt
  retrieval/                 chunking, BM25 and retrieval scoring for CUAD clauses (dex-retrieve)
  prompting.py               output schema and instructions for model extractors
  runner.py report.py gate.py cli.py telemetry.py
fixtures/replay/             recorded predictions: simulated, and the Haiku runs
fixtures/ocr/                Tesseract output for the scan-like dev set
tests/fixtures/              CORD- and CUAD-shaped samples (made-up content), API-shaped replies
docs/adr/                    decisions
docs/img/                    diagrams
```

Tracing: `DEX_TRACE_EXPORTER=console` prints spans; `otlp` (with `uv sync --extra otlp`) sends them to Jaeger or Langfuse via the standard `OTEL_EXPORTER_OTLP_*` variables.

## Data and license

Code: MIT ([LICENSE](LICENSE)).

The public datasets are not included in this repository, not even in part; download them from their publishers and convert them with `dex-import`:

- **CORD v2** (receipts): Park et al., "CORD: A Consolidated Receipt Dataset for Post-OCR Parsing", Document Intelligence Workshop at NeurIPS 2019. [github.com/clovaai/cord](https://github.com/clovaai/cord), data on [Hugging Face](https://huggingface.co/datasets/naver-clova-ix/cord-v2). CC BY 4.0.
- **CUAD v1** (contracts): Hendrycks, Burns, Chen and Ball, "CUAD: An Expert-Annotated NLP Dataset for Legal Contract Review", NeurIPS 2021 Datasets and Benchmarks Track. [github.com/The-Atticus-Project/cuad](https://github.com/The-Atticus-Project/cuad). CC BY 4.0.

The test fixtures shaped like these datasets (`tests/fixtures/cord`, `tests/fixtures/cuad`) are made up. Everything else in `fixtures/` comes from this project's own synthetic documents: Tesseract output for the scan-like copies and recorded model predictions. Full citations are in [NOTICE](NOTICE).
