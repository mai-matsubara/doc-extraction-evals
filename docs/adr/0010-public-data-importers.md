# ADR-0010: Public data through importers, never committed

- **Status**: Accepted
- **Date**: 2026-12-16

## Context

Synthetic documents have exact labels but come from one generator. Public datasets add real layouts and real annotation, but they carry licenses, are large, and have their own formats. Two are used here: CORD (photographed receipts with word-level annotations) and CUAD (contracts with lawyer-marked clauses), both published under CC BY 4.0.

## Decision

- Each dataset gets an importer (`dex-import cord|cuad`) that reads files the user has downloaded and writes the common document-set layout. Nothing is downloaded by code, and converted data goes under the git-ignored `data/` folder.
- Each dataset gets its own pack (`packs/cord`, `packs/cuad`) that records the source, license and citation.
- CORD: the photo becomes a one-page image PDF at 72 dpi so pixel boxes are point boxes. The annotated words are also written as an OCR cache, so the text pipeline runs without Tesseract; that text is cleaner than any OCR engine and is labelled as such.
- CUAD: the contract text is laid out on Letter pages with the position of every character kept, so the marked clauses have a page and a box. A new field type, `clause`, scores a prediction by token F1 against any marked passage (threshold in the pack, 0.5 by default).
- The importers are tested on small fixtures in the same shape, with made-up names. The real formats are checked against them on the first download, and any mismatch is fixed in the importer, not in the fixtures.

## Alternatives considered

| Option | Why not |
|---|---|
| Commit a sample of the data | Redistribution terms and repository size; the importer is enough to reproduce |
| Use the original CUAD contract PDFs | Their layouts vary and the annotations refer to extracted text; positions would be unreliable |
| Exact match for clauses | Marked passages differ in where they start and stop; F1 is the dataset's usual measure |

## Consequences

- Public packs can be scored like the synthetic one once the data is downloaded.
- The CORD pack has no consistency checks yet: whether prices add up on these receipts is checked on the real data first.
- Fixture tests show the importers do what they intend, not that the real files match; that is confirmed on first use.
