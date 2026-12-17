"""Cascade: run the cheapest extractor first and escalate only documents it cannot settle (ADR-0012).

A document moves to the next stage when the gold-free checks find a reason to
doubt the stage's output:

- a required field is empty,
- a value's quote is not on the page, or the quote does not contain the value,
- a consistency check covering the value fails,
- a numeric date reads two ways and the document does not settle which,
- the stage returned an error (for example, the output was cut off).

An optional field left empty is not a reason: an invoice without a due date
is common, and the final routing sends such fields to review anyway. There is
no threshold to tune, so nothing here can be fitted to a test set.

The whole document moves, and the next stage's prediction replaces the
previous one: values from different stages are never mixed, because the
consistency checks compare fields with each other. When the last stage still
has reasons, its prediction is kept and routing sends the doubtful fields to
review, as for any other extractor.
"""

from __future__ import annotations

from typing import Any

from doc_extraction_evals.docset import GoldDoc, GoldField, Prediction
from doc_extraction_evals.doctext import PageText
from doc_extraction_evals.extractors import DocInput, Extraction, Extractor
from doc_extraction_evals.pack import Pack
from doc_extraction_evals.scoring import score_document


def gold_free_rows(pack: Pack, doc_type: str, doc_id: str, pred: Prediction, pages: list[PageText]):
    """Score ``pred`` against an empty gold: only the evidence and consistency judgements count."""
    spec = pack.doc_type(doc_type)
    empty = GoldDoc(
        doc_id=doc_id,
        doc_type=doc_type,
        pack=pack.tag,
        fields={k: GoldField() for k in spec.fields},
        line_items=[],
    )
    return score_document(pack, empty, pred, pages).rows


def escalation_reasons(
    pack: Pack, doc_type: str, doc_id: str, result: Extraction, pages: list[PageText]
) -> list[str]:
    """Why this stage's output should not be final. Empty means: keep it."""
    if result.error:
        return ["error"]
    spec = pack.doc_type(doc_type)
    reasons: list[str] = []
    for row in gold_free_rows(pack, doc_type, doc_id, result.prediction, pages):
        if row.pred is None:
            fs = spec.fields.get(row.field)
            if fs is not None and fs.required:
                reasons.append(f"required_empty:{row.field}")
            continue
        if not row.quote_found:
            reasons.append(f"quote_not_found:{row.field}")
        elif not row.value_in_quote:
            reasons.append(f"value_not_in_quote:{row.field}")
        elif row.checks_ok is False:
            reasons.append(f"check_failed:{row.field}")
        elif row.date_reading_ok is False:
            reasons.append(f"date_unsettled:{row.field}")
    return reasons


class CascadeExtractor:
    """Stages tried in order; the first whose output raises no doubt is kept."""

    def __init__(self, pack: Pack, stages: list[Extractor], specs: list[str] | None = None) -> None:
        if len(stages) < 2:
            raise ValueError("a cascade needs at least two stages")
        self.pack = pack
        self.stages = stages
        self.name = "cascade:" + ">".join(s.name for s in stages)
        self.config = {"stages": specs or [s.name for s in stages]}

    def extract(self, doc: DocInput) -> Extraction:
        # Stages never see gold labels, even when the runner has them.
        blind = DocInput(doc.entry, doc.path, doc.pages)
        trail: list[dict[str, Any]] = []
        total = Extraction(Prediction())
        latency = 0.0
        for i, stage in enumerate(self.stages):
            result = stage.extract(blind)
            reasons = escalation_reasons(
                self.pack, doc.entry.doc_type, doc.entry.doc_id, result, doc.pages
            )
            trail.append(
                {
                    "stage": i + 1,
                    "extractor": stage.name,
                    "cost_usd": result.cost_usd,
                    "error": result.error,
                    "reasons": reasons,
                }
            )
            total.input_tokens += result.input_tokens
            total.output_tokens += result.output_tokens
            total.cost_usd += result.cost_usd
            latency += result.latency_ms or 0.0
            total.prediction, total.error = result.prediction, result.error
            if not reasons:
                break
        total.latency_ms = round(latency, 2)
        total.meta = {
            "cascade": trail,
            "final_stage": len(trail),
            "settled": not trail[-1]["reasons"],
        }
        return total
