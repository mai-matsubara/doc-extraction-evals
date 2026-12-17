"""``dex-extract``: extract fields from one PDF and say which ones need a human look.

Prints, per field: the value, the quoted evidence, whether the quote was found
on the page and contains the value, whether the consistency checks hold, and the
routing decision (``accept`` or ``review``). No gold labels are needed.

    uv run dex-extract path/to/invoice.pdf --doc-type invoice
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from doc_extraction_evals.docset import GoldDoc, GoldField, ManifestEntry
from doc_extraction_evals.doctext import pdf_pages
from doc_extraction_evals.extractors import DocInput, make_extractor
from doc_extraction_evals.pack import Pack, load_pack
from doc_extraction_evals.scoring import score_document


def inspect(pack: Pack, doc_type: str, path: Path, extractor_spec: str) -> dict[str, Any]:
    pages = pdf_pages(path)
    entry = ManifestEntry(
        doc_id=path.stem, doc_type=doc_type, file=str(path), pages=len(pages), source="user"
    )
    extractor = make_extractor(extractor_spec, pack)
    result = extractor.extract(DocInput(entry, path, pages))
    # Score against an empty gold: only the gold-free judgements (evidence, checks) are used.
    spec = pack.doc_type(doc_type)
    empty = GoldDoc(
        doc_id=path.stem,
        doc_type=doc_type,
        pack=pack.tag,
        fields={k: GoldField() for k in spec.fields},
        line_items=[],
    )
    scored = score_document(pack, empty, result.prediction, pages)
    fields = []
    for row in scored.rows:
        if row.pred is None and row.field.startswith("line_items"):
            continue
        pred = (
            result.prediction.fields.get(row.field)
            if not row.field.startswith("line_items")
            else None
        )
        fields.append(
            {
                "field": row.field.replace("[extra", "["),
                "value": row.pred,
                "quote": pred.evidence.quote if pred and pred.evidence else None,
                "quote_found": row.quote_found,
                "value_in_quote": row.value_in_quote,
                "checks_ok": row.checks_ok,
                "decision": "accept" if row.accepted(pack.routing) else "review",
            }
        )
    accepted = sum(f["decision"] == "accept" for f in fields)
    return {
        "document": str(path),
        "doc_type": doc_type,
        "extractor": extractor.name,
        "accepted": accepted,
        "to_review": len(fields) - accepted,
        "checks": _check_summary(scored.checks),
        "fields": fields,
        "error": result.error,
    }


def _check_summary(checks: list) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for c in checks:
        entry = out.setdefault(c.name, {"passed": 0, "failed": [], "skipped": 0})
        if c.passed is None:
            entry["skipped"] += 1
        elif c.passed:
            entry["passed"] += 1
        else:
            entry["failed"].append(c.detail)
    return out


def extract_main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("pdf", type=Path)
    ap.add_argument("--pack", default="invoices")
    ap.add_argument("--doc-type", required=True)
    ap.add_argument("--extractor", default="rules", help="rules (no API) for now")
    args = ap.parse_args(argv)
    print(
        json.dumps(
            inspect(load_pack(args.pack), args.doc_type, args.pdf, args.extractor),
            indent=1,
            default=str,
            ensure_ascii=False,
        )
    )
