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
import re
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

from doc_extraction_evals import telemetry
from doc_extraction_evals.docset import DocSet, Prediction
from doc_extraction_evals.doctext import pdf_pages
from doc_extraction_evals.extractors import (
    DocInput,
    Extraction,
    Extractor,
    make_extractor,
    replay_record,
)
from doc_extraction_evals.ocr import ocr_pages
from doc_extraction_evals.pack import Pack, load_pack
from doc_extraction_evals.scoring import FieldRow, score_document

FAIL_FAST = 3  # stop when the first this-many documents all fail


def run(
    pack: Pack,
    docset: DocSet,
    extractor: Extractor,
    out_dir: str | Path,
    run_id: str | None = None,
    limit: int | None = None,
    text_source: str = "pdf",
    ocr_cache: str | Path | None = None,
    max_usd: float | None = None,
) -> Path:
    """Run ``extractor`` over ``docset`` and score it.

    ``text_source`` says where page text comes from, for the extractor and for
    the evidence checks alike: ``pdf`` reads the text layer, ``ocr`` reads cached
    Tesseract output (``<docset>/ocr/<doc_id>/`` unless ``ocr_cache`` is given)
    and runs Tesseract for pages that are not cached yet.

    With ``max_usd``, the run stops before the next document once the cost
    spent so far exceeds it; ``meta.json`` then records ``stopped_early``.
    """
    if text_source not in ("pdf", "ocr"):
        raise ValueError(f"text_source must be pdf or ocr, not {text_source!r}")
    cache_root = Path(ocr_cache) if ocr_cache else docset.root / "ocr"
    telemetry.setup_tracing()
    run_id = run_id or f"{extractor.name.replace(':', '-')}-{dt.datetime.now():%Y%m%d-%H%M%S}"
    out = Path(out_dir) / run_id
    out.mkdir(parents=True, exist_ok=True)
    field_lines: list[str] = []
    doc_lines: list[str] = []
    pred_lines: list[str] = []  # replay format (extractors.ReplayExtractor)
    entries = list(docset)[:limit] if limit else list(docset)
    spent, stopped_early, done, failures = 0.0, False, 0, 0
    for entry in entries:
        if max_usd is not None and spent > max_usd:
            stopped_early = True
            break
        if done >= FAIL_FAST and failures == done:
            stopped_early = True  # every request so far failed: a broken setup, not bad luck
            break
        done += 1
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
            with telemetry.stage(
                "read_text", **{"dex.pages": entry.pages, "dex.text_source": text_source}
            ):
                pages = _pages(docset, entry, text_source, cache_root)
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
            spent += result.cost_usd
            failures += result.error is not None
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
        if result.latency_ms is None:
            result.latency_ms = round(wall_ms, 2)
        pred_lines.append(json.dumps(replay_record(entry.doc_id, extractor, result), default=str))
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
    (out / "predictions.jsonl").write_text("\n".join(pred_lines) + "\n")
    (out / "meta.json").write_text(
        json.dumps(
            {
                "run_id": run_id,
                "extractor": extractor.name,
                "config": extractor.config,
                "pack": pack.tag,
                "docset": str(docset.root),
                "text_source": text_source,
                "documents_run": done,
                "cost_usd": round(spent, 6),
                "stopped_early": stopped_early,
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


def confirm_api_run(extractor: Any, docset: DocSet, args: Any) -> bool:
    """Print the estimated cost; refuse above ``--max-usd``; run only with ``--yes``."""
    from doc_extraction_evals.claude import Estimate, estimate, guard

    entries = list(docset)[: args.limit] if args.limit else list(docset)
    docs = [
        DocInput(e, docset.path(e), _pages(docset, e, args.text_source, args.ocr_cache))
        for e in entries
    ]
    # A cascade calls its model stages only for escalated documents; the bound
    # assumes every document reaches every model stage.
    stages = [s for s in getattr(extractor, "stages", [extractor]) if hasattr(s, "input_mode")]
    total = 0.0
    for stage in stages:
        est = estimate(stage, docs, count_tokens=stage.input_mode != "text")
        print(f"{stage.name}: {est.line()}")
        total += est.cost_usd
    if len(stages) > 1 or stages[0] is not extractor:
        print(f"{extractor.name}: at most ${total:.4f} if every document reaches every stage")
    est = Estimate(len(docs), 0, 0, total, False)
    guard(est, args.max_usd)
    if not args.yes:
        print("estimate only; add --yes to run")
        return False
    return True


def _pages(docset: DocSet, entry: Any, text_source: str, ocr_cache: str | Path | None):
    if text_source == "ocr":
        root = Path(ocr_cache) if ocr_cache else docset.root / "ocr"
        return ocr_pages(docset.path(entry), root / entry.doc_id)
    return pdf_pages(docset.path(entry))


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
    ap.add_argument(
        "--text-source",
        choices=["pdf", "ocr"],
        default="pdf",
        help="pdf: the text layer; ocr: Tesseract output, cached under <docset>/ocr/",
    )
    ap.add_argument("--ocr-cache", help="folder for cached OCR output (default <docset>/ocr)")
    ap.add_argument(
        "--max-usd",
        type=float,
        default=1.0,
        help="API extractors: refuse a run whose estimated cost is above this (default 1.00)",
    )
    ap.add_argument(
        "--yes",
        action="store_true",
        help="API extractors: run after printing the estimate (without it, only estimate)",
    )
    args = ap.parse_args(argv)
    pack = load_pack(args.pack)
    docset = DocSet(args.docset)
    extractor = make_extractor(args.extractor, pack)
    uses_api = any(
        part.strip().startswith("claude") for part in re.split(r"[>]|cascade:", args.extractor)
    )
    if uses_api and not confirm_api_run(extractor, docset, args):
        return
    out = run(
        pack,
        docset,
        extractor,
        args.out,
        args.run_id,
        args.limit,
        text_source=args.text_source,
        ocr_cache=args.ocr_cache,
        max_usd=args.max_usd if args.extractor.startswith("claude") else None,
    )
    from doc_extraction_evals.report import render_report

    meta, fields, docs = read_rows(out)
    (out / "report.md").write_text(render_report(pack, meta, fields, docs))
    print(f"wrote {out}/report.md")


if __name__ == "__main__":
    main()
