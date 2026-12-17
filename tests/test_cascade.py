"""Cascade extractor (ADR-0012): escalation rules, and the dev numbers from recorded runs."""

from __future__ import annotations

from typing import ClassVar

import pytest
from conftest import ROOT

from doc_extraction_evals.cascade import CascadeExtractor, escalation_reasons
from doc_extraction_evals.docset import DocSet, Prediction
from doc_extraction_evals.doctext import pdf_pages
from doc_extraction_evals.extractors import DocInput, Extraction, OracleExtractor, make_extractor
from doc_extraction_evals.report import cascade_stages, summarize
from doc_extraction_evals.runner import read_rows, run

REC = ROOT / "fixtures" / "replay"


def _doc(dev: DocSet, i: int = 0) -> DocInput:
    e = dev.entries[i]
    return DocInput(e, dev.path(e), pdf_pages(dev.path(e)), dev.gold(e))


def _oracle(doc: DocInput) -> Extraction:
    return OracleExtractor().extract(doc)


def test_correct_output_is_not_escalated(pack, dev):
    doc = _doc(dev)
    assert (
        escalation_reasons(pack, doc.entry.doc_type, doc.entry.doc_id, _oracle(doc), doc.pages)
        == []
    )


def test_missing_required_field_and_errors_escalate_but_empty_optional_fields_do_not(pack, dev):
    doc = _doc(dev)
    spec = pack.doc_type(doc.entry.doc_type)
    required = next(
        k for k, f in spec.fields.items() if f.required and k in _oracle(doc).prediction.fields
    )
    optional = next(k for k, f in spec.fields.items() if not f.required)

    res = _oracle(doc)
    res.prediction.fields.pop(required)
    reasons = escalation_reasons(pack, doc.entry.doc_type, doc.entry.doc_id, res, doc.pages)
    assert reasons == [f"required_empty:{required}"]

    res = _oracle(doc)
    res.prediction.fields.pop(optional, None)
    assert escalation_reasons(pack, doc.entry.doc_type, doc.entry.doc_id, res, doc.pages) == []

    failed = Extraction(Prediction(), error="truncated: max_tokens reached")
    assert escalation_reasons(pack, doc.entry.doc_type, doc.entry.doc_id, failed, doc.pages) == [
        "error"
    ]


class _Spy:
    name = "spy"
    config: ClassVar[dict] = {}

    def __init__(self, result=None):
        self.seen = []
        self.result = result

    def extract(self, doc):
        self.seen.append(doc)
        return self.result or Extraction(Prediction(), error="nothing")


def test_stages_never_see_gold_and_stop_at_the_first_settled_one(pack, dev):
    doc = _doc(dev)
    first, last = _Spy(), _Spy(_oracle(doc))
    unused = _Spy()
    out = CascadeExtractor(pack, [first, last, unused]).extract(doc)
    assert all(d.gold is None for d in first.seen + last.seen)
    assert unused.seen == []
    assert out.meta["final_stage"] == 2 and out.meta["settled"]
    assert out.meta["cascade"][0]["reasons"] == ["error"]


def _rescore(pack, docset, spec, tmp_path, name, **kw):
    _, fields, docs = read_rows(run(pack, docset, make_extractor(spec, pack), tmp_path, name, **kw))
    wrong_accepted = sum(
        f["accepted"] and f["outcome"] not in ("correct", "correct_absent") for f in fields
    )
    return summarize(fields, docs), wrong_accepted, cascade_stages(docs)


def test_cascade_on_born_digital_dev_matches_all_images_at_half_the_cost(pack, dev, tmp_path):
    images = f"replay:{REC / 'haiku-5-5-text-images-dev.jsonl'}"
    s, wrong, stages = _rescore(pack, dev, f"cascade:rules>{images}", tmp_path, "d2")
    assert [(x["reached"], x["settled"]) for x in stages] == [(60, 36), (24, 22)]
    assert s["accuracy"] == pytest.approx(0.9995, abs=1e-3)
    assert wrong == 0 and s["hallucination_rate"] == 0.0
    assert s["cost_usd"] == pytest.approx(0.0271, abs=2e-4)  # all documents: $0.0588

    text = f"replay:{REC / 'haiku-5-5-text-dev.jsonl'}"
    s, wrong, stages = _rescore(pack, dev, f"cascade:rules>{text}>{images}", tmp_path, "d")
    assert [(x["reached"], x["settled"]) for x in stages] == [(60, 36), (24, 20), (4, 2)]
    assert wrong == 3  # text-only mistakes that pass every check stop at stage 2


def test_cascade_on_scans_keeps_errors_that_ocr_hides(pack, dev_dir, tmp_path):
    from doc_extraction_evals.synth.scan import scan_docset

    scan = DocSet(scan_docset(dev_dir, tmp_path / "scan", seed=7))
    kw = {"text_source": "ocr", "ocr_cache": ROOT / "fixtures" / "ocr" / "invoices-dev-scan"}
    images = f"replay:{REC / 'haiku-5-5-scan-images-dev.jsonl'}"
    s, wrong, stages = _rescore(pack, scan, f"cascade:rules>{images}", tmp_path, "e", **kw)
    assert [(x["reached"], x["settled"]) for x in stages] == [(60, 7), (53, 27)]
    # rules on OCR text settle 7 documents; values OCR misread pass the checks there
    assert wrong == 4
    assert s["accuracy"] == pytest.approx(0.9857, abs=1e-3)
