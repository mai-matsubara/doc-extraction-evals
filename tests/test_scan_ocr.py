"""Scan-like copies and the OCR text path, without Tesseract.

The OCR tests read TSV written in Tesseract's format. One is hand-written; the
end-to-end one is built from the source PDF's text layer, which stands in for a
perfect OCR engine. Neither says anything about Tesseract's accuracy.
"""

from __future__ import annotations

import hashlib

import pypdfium2 as pdfium
import pytest
from conftest import ROOT

from doc_extraction_evals.docset import DocSet
from doc_extraction_evals.doctext import find_quote, overlap_ratio, pdf_pages
from doc_extraction_evals.extractors import make_extractor
from doc_extraction_evals.ocr import OcrUnavailable, ocr_pages, page_text_from_tsv
from doc_extraction_evals.report import summarize
from doc_extraction_evals.runner import read_rows, run
from doc_extraction_evals.synth.scan import _rotate_box, scan_docset

HEADER = (
    "level\tpage_num\tblock_num\tpar_num\tline_num\tword_num\tleft\ttop\twidth\theight\tconf\ttext"
)


def _word(block, par, line, word, left, top, width, height, text):
    return f"5\t1\t{block}\t{par}\t{line}\t{word}\t{left}\t{top}\t{width}\t{height}\t95\t{text}"


def test_tsv_to_page_text():
    tsv = "\n".join(
        [
            HEADER,
            "1\t1\t0\t0\t0\t0\t0\t0\t2550\t3300\t-1\t",
            _word(1, 1, 1, 1, 300, 600, 200, 50, "Total"),
            _word(1, 1, 1, 2, 520, 600, 250, 50, "$1,204.50"),
            _word(1, 1, 2, 1, 300, 700, 120, 50, "Thanks"),
            _word(1, 1, 2, 2, 430, 700, 10, 50, " "),
        ]
    )
    page = page_text_from_tsv(tsv, dpi=300, page_height_pt=792)
    assert page.text == "Total $1,204.50\nThanks"
    assert len(page.boxes) == len(page.text)
    (start, end) = find_quote(page, "total $1,204.50")[0]
    x0, y0, x1, y1 = page.span_box(start, end)
    # 300 px = 72 pt; top 600 px, height 50 px -> y from 792 - 156 to 792 - 144
    assert (round(x0, 2), round(y0, 2), round(x1, 2), round(y1, 2)) == (72.0, 636.0, 184.8, 648.0)


def test_rotated_box_is_a_bounding_box():
    box = (100.0, 100.0, 200.0, 120.0)
    assert _rotate_box(box, 0.0, 300, 400) == box
    turned = _rotate_box(box, 1.5, 300, 400)
    assert overlap_ratio(box, turned) > 0.5
    assert turned[2] - turned[0] >= 99.9 and turned[3] - turned[1] > 20


@pytest.fixture(scope="module")
def scanned(dev_dir, tmp_path_factory):
    src = tmp_path_factory.mktemp("src")
    # A small copy of the dev set keeps this quick.
    ds = DocSet(dev_dir)
    lines = (dev_dir / "manifest.jsonl").read_text().splitlines()[:6]
    (src / "docs").mkdir()
    (src / "gold").mkdir()
    for e in list(ds)[:6]:
        (src / e.file).write_bytes(ds.path(e).read_bytes())
        (src / "gold" / f"{e.doc_id}.json").write_text(
            (dev_dir / "gold" / f"{e.doc_id}.json").read_text()
        )
    (src / "manifest.jsonl").write_text("\n".join(lines) + "\n")
    out = tmp_path_factory.mktemp("scan")
    scan_docset(src, out, seed=7)
    return src, out


def test_scan_is_image_only_and_deterministic(scanned, tmp_path):
    src, out = scanned
    ds = DocSet(out)
    for e in ds:
        assert "scanned" in e.tags
        assert all(p.text.strip() == "" for p in pdf_pages(ds.path(e)))
        assert "scanned" in ds.gold(e).tags
    again = scan_docset(src, tmp_path / "again", seed=7)
    for e in ds:
        a = hashlib.sha256(ds.path(e).read_bytes()).hexdigest()
        b = hashlib.sha256((again / e.file).read_bytes()).hexdigest()
        assert a == b


def test_scan_keeps_page_size_and_moves_boxes_a_little(scanned):
    src, out = scanned
    s, o = DocSet(src), DocSet(out)
    for e in s:
        a, b = pdfium.PdfDocument(s.path(e)), pdfium.PdfDocument(o.path(e))
        assert len(a) == len(b)
        for pa, pb in zip(a, b, strict=True):
            assert [round(v) for v in pa.get_size()] == [round(v) for v in pb.get_size()]
        g0, g1 = s.gold(e), o.gold(e)
        for name, f in g0.fields.items():
            for ev0, ev1 in zip(f.evidence, g1.fields[name].evidence, strict=True):
                assert ev0.quote == ev1.quote
                assert overlap_ratio(ev0.bbox, ev1.bbox) > 0.3


def _page_tsv(page, height: float, dpi: int) -> str:
    """Tesseract-format TSV for one page's text layer: a perfect OCR stand-in."""
    rows, line_no, word = [HEADER], 1, []  # word: (char, box) pairs
    words_on_line = 0
    s = dpi / 72

    def word_row(chars, line_no, word_no):
        boxes = [b for _, b in chars]
        x0, x1 = min(b[0] for b in boxes), max(b[2] for b in boxes)
        y0, y1 = min(b[1] for b in boxes), max(b[3] for b in boxes)
        return _word(
            1,
            1,
            line_no,
            word_no,
            round(x0 * s),
            round((height - y1) * s),
            max(1, round((x1 - x0) * s)),
            max(1, round((y1 - y0) * s)),
            "".join(c for c, _ in chars),
        )

    for ch, box in [*zip(page.text, page.boxes, strict=True), ("\n", None)]:
        if ch.isspace() or box is None:
            if word:
                words_on_line += 1
                rows.append(word_row(word, line_no, words_on_line))
                word = []
            if ch == "\n":
                line_no, words_on_line = line_no + 1, 0
        else:
            word.append((ch, box))
    return "\n".join(rows) + "\n"


def _tsv_from_text_layer(pdf_path, dpi=300) -> list[str]:
    doc = pdfium.PdfDocument(pdf_path)
    heights = [p.get_size()[1] for p in doc]
    doc.close()
    return [_page_tsv(pg, h, dpi) for pg, h in zip(pdf_pages(pdf_path), heights, strict=True)]


def test_ocr_cache_feeds_the_same_scoring(pack, scanned, tmp_path):
    src, out = scanned
    s, o = DocSet(src), DocSet(out)
    for e in s:
        for i, tsv in enumerate(_tsv_from_text_layer(s.path(e)), start=1):
            target = out / "ocr" / e.doc_id / f"p{i}.tsv"
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(tsv)
    base = run(pack, s, make_extractor("rules", pack), tmp_path, "pdf")
    ocr = run(pack, o, make_extractor("rules", pack), tmp_path, "ocr", text_source="ocr")
    _, f_pdf, d_pdf = read_rows(base)
    meta, f_ocr, d_ocr = read_rows(ocr)
    assert meta["text_source"] == "ocr"
    a, b = summarize(f_pdf, d_pdf), summarize(f_ocr, d_ocr)
    assert b["accuracy"] == pytest.approx(a["accuracy"], abs=0.03)
    assert b["quote_found_rate"] > 0.9


def test_ocr_without_cache_or_tesseract_says_so(scanned, tmp_path, monkeypatch):
    _, out = scanned
    monkeypatch.setattr("doc_extraction_evals.ocr.shutil.which", lambda _: None)
    first = DocSet(out).entries[0]
    with pytest.raises(OcrUnavailable):
        ocr_pages(out / first.file, tmp_path / "empty-cache")


def test_rows_join_columns_split_by_tesseract():
    # One printed row whose cells Tesseract put in separate blocks.
    tsv = "\n".join(
        [
            HEADER,
            _word(1, 1, 1, 1, 300, 600, 300, 40, "Widget"),
            _word(2, 1, 1, 1, 1500, 604, 60, 40, "3"),
            _word(3, 1, 1, 1, 2000, 598, 200, 40, "12.00"),
            _word(1, 1, 2, 1, 300, 700, 300, 40, "Gadget"),
        ]
    )
    page = page_text_from_tsv(tsv, dpi=300, page_height_pt=792)
    assert page.text == "Widget 3 12.00\nGadget"


def test_rules_on_recorded_tesseract_output(pack, dev_dir, tmp_path):
    """Tesseract 5.5.5 output for the scan-like dev set, recorded in fixtures/ocr/.

    Pins the text-layer vs. OCR gap so a change to OCR handling shows up.
    """
    scan = scan_docset(dev_dir, tmp_path / "scan", seed=7)
    cache = ROOT / "fixtures" / "ocr" / "invoices-dev-scan"
    out = run(
        pack,
        DocSet(scan),
        make_extractor("rules", pack),
        tmp_path,
        "ocr",
        text_source="ocr",
        ocr_cache=cache,
    )
    _, fields, docs = read_rows(out)
    s = summarize(fields, docs)
    assert s["accuracy"] == pytest.approx(0.630, abs=2e-3)
    assert s["header_accuracy"] == pytest.approx(0.772, abs=2e-3)
