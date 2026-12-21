# ADR-0013: Clause retrieval measured on its own: page-bound chunks, BM25, overlap with CUAD's marked passages

- **Status**: Accepted
- **Date**: 2026-12-20

## Context

The next step for the contract pack is to find a clause type in a contract and explain what it means for the reader (its risk, for example). That answer can be wrong for two different reasons: the search never surfaced the clause, or the clause was in front of the writer and the explanation is wrong. If both are scored as one number, a better prompt and a better search look the same, and a fix to one can hide a regression in the other. CUAD marks, for each contract and each of its 41 categories, the exact character ranges lawyers chose, or says there is none, so retrieval can be scored without any model or judge.

## Decision

Retrieval is a separate, free, deterministic stage (`dex-retrieve`) whose output is a ranked list of chunks with a page and a character range per contract and category, scored against CUAD's marked passages before any explanation is written.

**Chunks.** The text is the one the CUAD importer prints on its pages (`public.cuad.layout`), so a chunk's range points into the same text, and to the same page, that `dex-extract` reads. Rules, in order: a chunk never crosses a page; a paragraph is kept whole if it fits in the chunk being built, else the chunk ends before it; a paragraph longer than the limit is cut at a line end; short paragraphs on one page are packed together up to the limit (800 characters by default). Chunks do not overlap, so each printed character belongs to one chunk and "the chunk holding this clause" is well defined.

**Search.** Okapi BM25 (k1 = 1.5, b = 0.75), one index per contract, written in under 100 lines of Python: no new dependency. Tokens are lower-cased letters and digits, minus a short stop-word list, with a crude suffix stripper applied the same way to queries and chunks. One query per category: the CUAD category name plus a short description written for this project, kept in `packs/cuad/retrieval_queries.yaml` with a version number. The queries were written before any result was seen. After the first full run, the stripper's minimum stem length was lowered from 4 to 3 characters because a unit test showed "laws" and "law" did not meet; on all 510 contracts the all-pairs means moved by less than 0.01, while single categories moved more (Agreement Date recall@1 from 0.249 to 0.185).

**Scoring.** A chunk is relevant when its range overlaps a marked passage by at least one character. Per contract and category with at least one marked passage: hit@k (a relevant chunk in the top k), recall@k (share of marked passages a top-k chunk overlaps), coverage@k (share of the passages' non-space characters inside the top-k chunks), reciprocal rank, and the exact expected hit@k of a random order of the same chunks, for k = 1, 3, 5, 10. Pairs where CUAD marks nothing are left out of these means and counted apart; for them only the top-1 score is kept, and its AUROC against the pairs that have the clause shows how far the score alone could tell "absent" from "present". No threshold is chosen.

**Separating the two failures later.** Each row of `retrieval.jsonl` keeps the contract (title and document id), the category, the query version, the status (present, absent, unlabelled), the marked ranges and the top 10 chunks with rank, page, start, end and score. The explanation stage will read these rows and be scored in three groups:

1. present and hit@k = 1: the writer had the clause; an error here is an explanation error;
2. present and hit@k = 0: a retrieval failure, counted as such and not judged as an explanation;
3. absent: the right answer is "this contract has no such clause"; scored apart.

A second run of the explanation stage with the marked passages themselves as input ("oracle retrieval") gives the explanation's accuracy with retrieval taken out, the same way the gold-reading oracle checks the extraction harness.

## Alternatives considered

| Option | Why not |
|---|---|
| Fixed-size windows with overlap | Overlap makes one clause count as several hits and blurs "which chunk held it"; windows also cut across pages, so a cited range would not map to one page |
| One chunk per paragraph | CUAD texts mix one-line paragraphs (headings, hard-wrapped lines) with page-long ones: thousands of tiny chunks or a few huge ones |
| A BM25 library (`rank_bm25` and the like) | Small gain for a new dependency; the formula is short and the tests pin it |
| Dense embeddings | Need a model download or an API; this stage is meant to run free and offline in CI. A natural next comparison, against these numbers |
| An index over all contracts | The task is "find this clause in this contract"; corpus-wide statistics would let other contracts change one contract's ranking |
| A threshold on the top score for "absent" | Raw BM25 scores grow with contract length and query; any threshold would be fitted to this set. AUROC reports the separation without choosing one |

## Consequences

- Retrieval can be changed (chunk size, a stemmer, another ranker) and compared run to run with no model cost; output is byte-identical between runs.
- A chunk is the unit of credit: a large chunk that touches a short clause counts as a hit. coverage@k and the chunk count per contract are reported so this is visible, and `--max-chars` changes it.
- Category names written for this project are part of the query; a reworded query is a new version and earlier results do not compare.
- Short contracts have few chunks (median 16.5 in the 20 imported ones), so their top 10 is most of the contract; the expected random hit@k is reported beside hit@k for that reason, and the full 510-contract run is the one to read.
- Revisit when the explanation stage shows that its failures are mostly retrieval failures in a few categories (date and party fields, volume restrictions score lowest), or when a free local embedding model is acceptable as a dependency.
