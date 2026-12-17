"""``dex-eval``: run an extractor over a document set and score every field.

Writes a run folder::

    reports/runs/<run_id>/meta.json      extractor, config, pack, docset, totals
    reports/runs/<run_id>/fields.jsonl   one scored row per document x field
    reports/runs/<run_id>/docs.jsonl     one row per document: checks, tokens, cost, time, trace id

One document is one trace; text extraction, extraction, checks and scoring are
child spans (ADR-0006). Rows carry the trace id so a bad field can be opened in
a trace viewer.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

from doc_extraction_evals import telemetry
from doc_extraction_evals.docset import DocSet, Prediction
from doc_extraction_evals.doctext import pdf_pages
from doc_extraction_evals.extractors import DocInput, Extraction, Extractor, make_extractor
from doc_extraction_evals.pack import Pack, load_pack
from doc_extraction_evals.scoring import FieldRow, score_document


def run(
    pack: Pack,
    docset: DocSet,
    extractor: Extractor,
    out_dir: str | Path,
    run_id: str | None = None,
    limit: int | None = None,
) -> Path:
    telemetry.setup_tracing()
    run_id = run_id or f"{extractor.name.replace(':', '-')}-{dt.datetime.now():%Y%m%d-%H%M%S}"
    out = Path(out_dir) / run_id
    out.mkdir(parents=True, exist_ok=True)
    field_lines: list[str] = []
    doc_lines: list[str] = []
    entries = list(docset)[:limit] if limit else list(docset)
    for entry in entries:
        with telemetry.tracer().start_as_current_span(
            "extract_document",
            attributes={
                "dex.doc_id": entry.doc_id,
                "dex.doc_type": entry.doc_type,
                "dex.extractor": extractor.name,
                "dex.pack": pack.tag,
            },
        ) as span:
            trace_id = telemetry.trace_id_hex(span)
            with telemetry.stage("read_text", **{"dex.pages": entry.pages}):
                pages = pdf_pages(docset.path(entry))
            gold = docset.gold(entry)
            started = time.perf_counter()
            with telemetry.stage("extract") as ex_span:
                try:
                    result = extractor.extract(DocInput(entry, docset.path(entry), pages, gold))
                except Exception as e:  # noqa: BLE001 - a failed document is recorded, not fatal
                    result = Extraction(Prediction(), error=f"{type(e).__name__}: {e}")
                ex_span.set_attribute("gen_ai.usage.input_tokens", result.input_tokens)
                ex_span.set_attribute("gen_ai.usage.output_tokens", result.output_tokens)
            wall_ms = (time.perf_counter() - started) * 1000
            with telemetry.stage("score"):
                scored = score_document(pack, gold, result.prediction, pages)
            span.set_attribute("dex.correct", sum(r.is_correct for r in scored.rows))
            span.set_attribute("dex.fields", len(scored.rows))
        for row in scored.rows:
            field_lines.append(
                json.dumps(
                    {
                        "run_id": run_id,
                        "extractor": extractor.name,
                        "trace_id": trace_id,
                        "accepted": row.accepted(pack.routing),
                        **row.to_json(),
                    },
                    default=str,
                )
            )
        doc_lines.append(
            json.dumps(
                {
                    "run_id": run_id,
                    "doc_id": entry.doc_id,
                    "doc_type": entry.doc_type,
                    "source": entry.source,
                    "tags": entry.tags,
                    "trace_id": trace_id,
                    "doc_type_correct": scored.doc_type_correct,
                    "error": result.error,
                    "input_tokens": result.input_tokens,
                    "output_tokens": result.output_tokens,
                    "cost_usd": result.cost_usd,
                    "latency_ms": result.latency_ms
                    if result.latency_ms is not None
                    else round(wall_ms, 2),
                    "checks": [asdict(c) for c in scored.checks],
                    "meta": result.meta,
                },
                default=str,
            )
        )
    (out / "fields.jsonl").write_text("\n".join(field_lines) + "\n")
    (out / "docs.jsonl").write_text("\n".join(doc_lines) + "\n")
    (out / "meta.json").write_text(
        json.dumps(
            {
                "run_id": run_id,
                "extractor": extractor.name,
                "config": extractor.config,
                "pack": pack.tag,
                "docset": str(docset.root),
                "documents": len(entries),
                "created": dt.datetime.now().isoformat(timespec="seconds"),
            },
            indent=1,
        )
        + "\n"
    )
    telemetry.flush()
    return out


def read_rows(run_dir: str | Path) -> tuple[dict[str, Any], list[dict], list[dict]]:
    run_dir = Path(run_dir)
    meta = json.loads((run_dir / "meta.json").read_text())
    fields = [json.loads(x) for x in (run_dir / "fields.jsonl").read_text().splitlines() if x]
    docs = [json.loads(x) for x in (run_dir / "docs.jsonl").read_text().splitlines() if x]
    return meta, fields, docs


def to_field_rows(dicts: list[dict]) -> list[FieldRow]:
    keep = FieldRow.__dataclass_fields__.keys()
    return [FieldRow(**{k: d[k] for k in keep if k in d}) for d in dicts]


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--pack", default="invoices")
    ap.add_argument("--docset", default="data/invoices-dev")
    ap.add_argument(
        "--extractor",
        default="rules",
        help="oracle | rules | perturbed[:seed[:rate]] | replay:<path.jsonl>",
    )
    ap.add_argument("--out", default="reports/runs")
    ap.add_argument("--run-id")
    ap.add_argument("--limit", type=int)
    args = ap.parse_args(argv)
    pack = load_pack(args.pack)
    out = run(
        pack,
        DocSet(args.docset),
        make_extractor(args.extractor, pack),
        args.out,
        args.run_id,
        args.limit,
    )
    from doc_extraction_evals.report import render_report

    meta, fields, docs = read_rows(out)
    (out / "report.md").write_text(render_report(pack, meta, fields, docs))
    print(f"wrote {out}/report.md")


if __name__ == "__main__":
    main()
