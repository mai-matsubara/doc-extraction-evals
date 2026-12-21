"""Importers for public data, on small fixtures shaped like the real files.

The fixtures use made-up names and amounts. They pin the conversion logic;
whether the real downloads match this shape is checked on first use (ADR-0010).
"""

from __future__ import annotations

import itertools
import json
import shutil

import pytest
from conftest import ROOT
from PIL import Image, ImageDraw

from doc_extraction_evals.compare import same_value, token_f1
from doc_extraction_evals.docset import DocSet
from doc_extraction_evals.doctext import find_quote, overlap_ratio, pdf_pages
from doc_extraction_evals.extractors import make_extractor
from doc_extraction_evals.ocr import ocr_pages
from doc_extraction_evals.pack import load_pack
from doc_extraction_evals.public.cli import main as import_main
from doc_extraction_evals.public.cord import import_cord
from doc_extraction_evals.public.cuad import _doc_id, import_cuad, layout, sanitize
from doc_extraction_evals.report import summarize
from doc_extraction_evals.runner import read_rows, run

FIX = ROOT / "tests" / "fixtures"


@pytest.fixture(scope="module")
def cord_src(tmp_path_factory):
    src = tmp_path_factory.mktemp("cord-src")
    shutil.copytree(FIX / "cord" / "json", src / "json")
    ann = json.loads((src / "json" / "receipt_00000.json").read_text())
    size = ann["meta"]["image_size"]
    img = Image.new("L", (size["width"], size["height"]), 255)
    draw = ImageDraw.Draw(img)
    for line in ann["valid_line"]:
        for w in line["words"]:
            draw.text((w["quad"]["x1"], w["quad"]["y1"]), w["text"], fill=0)
    (src / "image").mkdir()
    img.save(src / "image" / "receipt_00000.png")
    return src


@pytest.fixture(scope="module")
def cord(cord_src, tmp_path_factory):
    out = tmp_path_factory.mktemp("cord")
    import_cord(cord_src, out, "cord@v1")
    return DocSet(out)


def test_cord_gold(cord):
    (entry,) = list(cord)
    assert entry.doc_id == "cord-receipt_00000" and entry.doc_type == "receipt"
    gold = cord.gold(entry)
    assert gold.fields["total"].value == "63.800"
    assert gold.fields["tax"].value == "5.800"
    assert [i["description"].value for i in gold.line_items] == ["NASI GORENG", "ES TEH"]
    assert [i["quantity"].value for i in gold.line_items] == ["2", "1"]
    # image y=280..302 px on a 340 px page -> PDF y 38..60
    assert gold.fields["total"].evidence[0].bbox == (320, 38, 386, 60)
    assert all(p.text == "" for p in pdf_pages(cord.path(entry)))  # a photo: no text layer


def test_cord_provided_words_read_as_ocr(cord):
    (entry,) = list(cord)
    (page,) = ocr_pages(cord.path(entry), cord.root / "ocr" / entry.doc_id)
    assert page.text.splitlines()[0] == "NASI GORENG 2 50.000"
    (span,) = find_quote(page, "63.800")
    box = page.span_box(*span)
    assert overlap_ratio(box, cord.gold(entry).fields["total"].evidence[0].bbox) > 0.9


def test_cord_oracle_scores_full_marks_on_provided_words(cord, tmp_path):
    pack = load_pack("cord")
    out = run(pack, cord, make_extractor("oracle", pack), tmp_path, "o", text_source="ocr")
    _, fields, docs = read_rows(out)
    s = summarize(fields, docs)
    assert s["accuracy"] == 1.0 and s["quote_found_rate"] == 1.0
    assert all(f["location_match"] for f in fields if f["location_match"] is not None)


@pytest.fixture(scope="module")
def cuad(tmp_path_factory):
    out = tmp_path_factory.mktemp("cuad")
    import_cuad(FIX / "cuad" / "sample.json", out, "cuad@v1")
    return DocSet(out)


def test_cuad_layout_keeps_offsets():
    text = sanitize("Alpha beta gamma ✓ delta\n\nepsilon " + "word " * 200)
    assert "✓" not in text and len(text) == len("Alpha beta gamma x delta\n\nepsilon ") + 1000
    lines = layout(text)
    assert lines[0].start == 0 and text[lines[0].start : lines[0].end].startswith("Alpha")
    assert all(a.end <= b.start for a, b in itertools.pairwise(lines))


def test_cuad_gold_and_pages(cuad):
    by_id = {e.doc_id: e for e in cuad}
    long, short = (
        by_id[_doc_id("FERNWAY_SUPPLY_AGREEMENT")],
        by_id[_doc_id("QUILLBROOK_SERVICES_AGREEMENT")],
    )
    assert long.pages >= 2 and short.pages == 1
    gold = cuad.gold(long)
    assert gold.fields["agreement_date"].value == ["March 3, 2021"]
    law = gold.fields["governing_law"]
    assert law.evidence[0].page == long.pages  # the last clause sits on the last page
    short_gold = cuad.gold(short)
    assert short_gold.fields["cap_on_liability"].value is None
    assert "absent:cap_on_liability" in short_gold.tags


def test_cuad_oracle_full_marks_and_evidence_located(cuad, tmp_path):
    pack = load_pack("cuad")
    out = run(pack, cuad, make_extractor("oracle", pack), tmp_path, "o")
    _, fields, docs = read_rows(out)
    s = summarize(fields, docs)
    assert s["accuracy"] == 1.0 and s["quote_found_rate"] == 1.0
    assert all(f["location_match"] for f in fields if f["location_match"] is not None)
    absent = [f for f in fields if f["outcome"] == "correct_absent"]
    assert len(absent) == 5  # the short contract only has a governing-law clause


def test_cuad_max_pages_skips_long_contracts(tmp_path):
    import_cuad(FIX / "cuad" / "sample.json", tmp_path, "cuad@v1", max_pages=1)
    assert [e.doc_id for e in DocSet(tmp_path)] == [_doc_id("QUILLBROOK_SERVICES_AGREEMENT")]


def test_cuad_ids_unique_when_titles_share_a_long_prefix(tmp_path):
    # Made-up titles alike in their first 60 slug characters, as some CUAD filings are.
    data = json.loads((FIX / "cuad" / "sample.json").read_text())
    base = data["data"][1]
    stem = "NORTHWIND_HOLDINGS_INC_04_28_2020_EX_99_SERVICES_AGREEMENT_FOR_THE_"
    titles = [stem + "EAST_REGION", stem + "WEST_REGION"]
    data["data"] = [{**base, "title": t} for t in titles]
    src = tmp_path / "same_prefix.json"
    src.write_text(json.dumps(data))
    ids = [_doc_id(t) for t in titles]
    assert ids[0] != ids[1] and ids[0].startswith("cuad-northwind-holdings-inc-04-28-2020")
    ds = DocSet(import_cuad(src, tmp_path / "out", "cuad@v1"))
    assert sorted(e.doc_id for e in ds) == sorted(ids)
    assert len((ds.root / "manifest.jsonl").read_text().splitlines()) == 2


def test_write_docset_stops_on_duplicate_ids(tmp_path):
    data = json.loads((FIX / "cuad" / "sample.json").read_text())
    data["data"] = [data["data"][1], data["data"][1]]  # the same title twice
    src = tmp_path / "twice.json"
    src.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="duplicate doc_id"):
        import_cuad(src, tmp_path / "out", "cuad@v1")
    assert not (tmp_path / "out").exists()


def test_clause_comparison():
    spec = load_pack("cuad").doc_type("contract").fields["governing_law"]
    tol = load_pack("cuad").tolerances
    gold = ["This Agreement is governed by the laws of the State of Delaware."]
    assert same_value(spec, gold, "governed by the laws of the State of Delaware", tol)
    assert not same_value(spec, gold, "Delaware", tol)  # too short to count as the clause
    assert token_f1("a b c", "a b c") == 1.0 and token_f1("a", "") == 0.0


def test_import_cli(cord_src, tmp_path, capsys):
    import_main(["cord", "--src", str(cord_src), "--out", str(tmp_path / "c"), "--limit", "1"])
    assert "wrote" in capsys.readouterr().out
    assert len(DocSet(tmp_path / "c")) == 1
