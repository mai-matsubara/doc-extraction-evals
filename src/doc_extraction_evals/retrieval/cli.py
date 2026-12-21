"""``dex-retrieve``: score BM25 clause retrieval on CUAD contracts (ADR-0013).

    uv run dex-retrieve --src <downloaded CUAD_v1.json> --docset data/cuad --run-id retrieval-cuad20
    uv run dex-retrieve --src <downloaded CUAD_v1.json> --run-id retrieval-cuad-all

Writes reports/runs/<run_id>/:
    retrieval.jsonl   one row per contract x category: status (present / absent /
                      unlabelled), marked passages, the top 10 chunks (rank, page,
                      start, end, score) and the metrics
    summary.json      config (source file hash, chunking, BM25, query version) and totals
    summary.md        the table printed at the end

No model is called and nothing is downloaded; the run is deterministic.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from doc_extraction_evals.pack import PACKS_DIR
from doc_extraction_evals.retrieval.chunks import DEFAULT_MAX_CHARS
from doc_extraction_evals.retrieval.evaluate import (
    KS,
    evaluate,
    load_contracts,
    load_queries,
    summarize,
    summary_markdown,
)

DEFAULT_QUERIES = PACKS_DIR / "cuad" / "retrieval_queries.yaml"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--src", required=True, help="CUAD's JSON file (CUAD_v1.json)")
    ap.add_argument("--docset", help="only the contracts dex-import put in this folder")
    ap.add_argument("--queries", default=str(DEFAULT_QUERIES))
    ap.add_argument("--max-chars", type=int, default=DEFAULT_MAX_CHARS, help="chunk size limit")
    ap.add_argument("--k1", type=float, default=1.5)
    ap.add_argument("--b", type=float, default=0.75)
    ap.add_argument("--limit", type=int, help="at most this many contracts")
    ap.add_argument("--max-pages", type=int, help="skip contracts longer than this")
    ap.add_argument("--out", default="reports/runs")
    ap.add_argument("--run-id", default="retrieval-cuad")
    args = ap.parse_args(argv)

    src, queries_path = Path(args.src), Path(args.queries)
    version, queries = load_queries(queries_path)
    contracts = load_contracts(src, args.docset, args.limit, args.max_pages)
    if not contracts:
        raise SystemExit("no contracts selected")
    rows = evaluate(contracts, queries, version, args.max_chars, args.k1, args.b)
    summary = summarize(rows)
    summary["config"] = {
        "src": src.name,
        "src_sha256": _sha256(src),
        "docset": args.docset,
        "limit": args.limit,
        "max_pages": args.max_pages,
        "queries": queries_path.name,
        "queries_sha256": _sha256(queries_path),
        "query_version": version,
        "chunking": {"max_chars": args.max_chars, "pages": "never crossed", "overlap": 0},
        "bm25": {"k1": args.k1, "b": args.b, "index": "per contract"},
        "ks": list(KS),
        "relevant": "chunk overlaps a marked passage by >= 1 character",
    }
    summary["chunks"] = sum(r["n_chunks"] for r in rows if r["category"] == rows[0]["category"])

    out = Path(args.out) / args.run_id
    out.mkdir(parents=True, exist_ok=True)
    with (out / "retrieval.jsonl").open("w") as f:
        for row in rows:
            f.write(json.dumps(row, sort_keys=True) + "\n")
    (out / "summary.json").write_text(json.dumps(summary, indent=1, sort_keys=True) + "\n")
    table = summary_markdown(summary)
    head = (
        f"# Clause retrieval: {summary['contracts']} contracts, {summary['chunks']} chunks, "
        f"queries v{version}, max_chars {args.max_chars}, BM25 k1={args.k1} b={args.b}\n\n"
    )
    (out / "summary.md").write_text(head + table)
    print(head + table)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
