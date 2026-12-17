# ADR-0009: Scan-like copies, and OCR output stored as text

- **Status**: Accepted
- **Date**: 2026-12-16

## Context

Many real documents are scans or photos with no text layer. The pipeline then needs page text from OCR, or a model that reads page images. Both should run on the same documents and the same gold labels, so that a drop in accuracy can be blamed on the input and not on a different test set. CI must stay offline, and OCR engines give slightly different output between versions.

## Decision

- `dex-generate --scan` writes a scan-like copy of a synthetic set: each page rendered to grayscale, tilted by up to 1.5°, speckled, sometimes blurred, JPEG-compressed and saved as an image-only PDF at the same page size. Gold boxes are rotated with the page. Doc ids stay the same, so the text and scanned versions of one document can be compared.
- `ocr.py` turns Tesseract's TSV word boxes into the same page-text structure the evidence checks use for text PDFs. Tesseract output is cached as one TSV file per page under `<docset>/ocr/<doc_id>/`, and the runner reads the cache first (`dex-eval --text-source ocr`).
- With `--text-source ocr`, the extractor and the evidence checks both see the OCR text. That is what the pipeline would have in use, so a quote is judged against what was actually readable.
- Printed rows are rebuilt from word positions rather than taken from Tesseract's block structure, which splits a table row into one line per column. Going left to right, a word joins the row whose last word is level with it, so a row may drift slowly on a tilted page.
- Tests use TSV written by hand or built from a text layer (a perfect-OCR stand-in), and Tesseract 5.5.5 output for the scan-like dev set recorded in `fixtures/ocr/`, never Tesseract itself.

## Alternatives considered

| Option | Why not |
|---|---|
| Score scanned documents against the original text layer | Hides OCR errors that the pipeline would face in use |
| Run Tesseract in CI | Needs a system package and makes results depend on its version |
| A neural OCR model | Heavier to install; Tesseract is enough to show the effect of a noisy text source |

## Consequences

- One document set gives two conditions (text layer, scan), with identical gold.
- Cached OCR output makes runs repeatable and lets CI cover the OCR path.
- The scan effects are simple. They are a stress test, not a model of any real scanner.
