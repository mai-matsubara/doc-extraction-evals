# ADR-0004: Check evidence deterministically: quote found, value in quote, position

- **Status**: Accepted
- **Date**: 2026-12-16

## Context

Asking a model to cite where it read a value is only useful if the citation is checked. A judge model would cost money on every field and could agree with a wrong citation.

## Decision

Every predicted value carries `{page, quote}`. Three checks run without a model: the quote is found on that page (case and whitespace ignored, so line breaks do not matter), the quote contains the value (by type: an amount, a date reading, a normalised name), and, when gold has a position, the quote's glyph boxes overlap the gold box (intersection over the smaller box at least 0.5). Page text and glyph boxes come from the PDF text layer through pypdfium2; OCR output will fill the same structure.

## Alternatives considered

| Option | Why not |
|---|---|
| Ask the model for bounding boxes | Coordinates from models are unreliable and differ by input format |
| Fuzzy quote matching | Accepts paraphrased "quotes", which defeats the check |
| Intersection over the gold area | Glyph boxes are tighter than line boxes, so single characters such as a quantity of "1" fail |

## Addendum (2026-12-16): loose matching for OCR text

With quotes read from page images and checked against Tesseract's text, 5.8% of quotes for correct values were not found: OCR adds punctuation and dashes and misreads letters. A second, loose match now runs when the exact match fails. It compares letters and digits only; the digits must be identical and grouped into the same numbers (`11,72` does not match `1 172`), and at most 10% of the compared characters may differ (rounded down, so short quotes must match exactly). The row records `quote_match: exact | loose`, and the routing switch `accept_loose_quotes` (on in every pack) turns it off for comparison. This is not the fuzzy matching rejected above: a paraphrase or a changed number does not pass. Measured on the recorded runs: on scan images, 48 of 116 unfound quotes recovered (auto-accept 88.2% → 90.5%), no change in wrong-but-accepted on any run, and in a stress test no quote altered by one digit (0 of 1,194) or one word (0 of 712) matched. A 20% tolerance was tried and rejected: 117 of 712 altered words passed.

## Consequences

- The first two checks need no gold, so they can run in production and drive routing (ADR-0005).
- A quote that repeats elsewhere on the page counts as found; the position check tells the cases apart when gold positions exist.
- Revisit for photographed documents, where OCR text may not match the printed text exactly.
