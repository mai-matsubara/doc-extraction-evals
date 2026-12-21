"""Clause retrieval (ADR-0013) on the made-up CUAD-shaped fixture: no API, no network."""

from __future__ import annotations

import itertools
import json

import pytest
from conftest import ROOT

from doc_extraction_evals.public.cuad import _doc_id, import_cuad, layout, sanitize
from doc_extraction_evals.retrieval.bm25 import BM25, stem, tokenize
from doc_extraction_evals.retrieval.chunks import Chunk, chunk_lines
from doc_extraction_evals.retrieval.cli import DEFAULT_QUERIES
from doc_extraction_evals.retrieval.cli import main as retrieve_main
from doc_extraction_evals.retrieval.evaluate import (
    auroc,
    evaluate,
    load_contracts,
    load_queries,
    score_pair,
    summarize,
)

FERNWAY = _doc_id("FERNWAY_SUPPLY_AGREEMENT")
QUILLBROOK = _doc_id("QUILLBROOK_SERVICES_AGREEMENT")
SRC = ROOT / "tests" / "fixtures" / "cuad" / "sample.json"


@pytest.fixture(scope="module")
def contracts():
    return load_contracts(SRC)


def _long_text() -> str:
    paras = [
        f"Section {i}. " + "The supplier shall deliver goods on time. " * (i % 7 + 1)
        for i in range(60)
    ]
    paras.insert(10, "X" * 3)  # a tiny paragraph
    paras.insert(20, "Long clause " + "word " * 400)  # longer than any chunk
    return "\n".join(paras)


@pytest.mark.parametrize("max_chars", [200, 800, 3000])
def test_chunks_partition_the_printed_text(max_chars):
    text = sanitize(_long_text())
    lines = layout(text)
    chunks = chunk_lines(text, lines, max_chars)
    # every line is in exactly one chunk, chunks are in order and never overlap
    for a, b in itertools.pairwise(chunks):
        assert a.end <= b.start
    owners = [[c.index for c in chunks if c.start <= ln.start and ln.end <= c.end] for ln in lines]
    assert all(len(o) == 1 for o in owners)
    # a chunk is on one page and within the limit (one line is far shorter than any limit)
    for c in chunks:
        pages = {ln.page for ln in lines if c.start <= ln.start < c.end}
        assert pages == {c.page}
        assert c.end - c.start <= max_chars
    assert [c.index for c in chunks] == list(range(len(chunks)))


def test_chunks_keep_a_paragraph_whole_when_it_fits():
    text = "Intro line.\n" + "Alpha clause text here. " * 10 + "\n" + "Beta clause text here. " * 10
    lines = layout(text)
    chunks = chunk_lines(text, lines, max_chars=300)
    beta = text.index("Beta")
    owner = next(c for c in chunks if c.start <= beta < c.end)
    assert owner.start == beta  # Beta did not fit after Alpha, so it starts a chunk
    assert text[owner.start : owner.end].rstrip().endswith("here.")


def test_chunks_never_cross_a_page():
    text = sanitize(_long_text())
    lines = layout(text)
    assert lines[-1].page > 1
    chunks = chunk_lines(text, lines, max_chars=100_000)
    assert len(chunks) == lines[-1].page  # one chunk per page when the limit is huge


def test_stemming_joins_word_forms():
    assert stem("terminate") == stem("terminated") == stem("termination") == stem("terminating")
    assert stem("policies") == stem("policy")
    assert stem("business") == "business"
    assert tokenize("The Laws of the State of Delaware") == ["law", "stat", "delawar"]


def test_bm25_ranks_the_matching_passage_first_and_breaks_ties_by_order():
    passages = [
        "Payment is due within thirty days.",
        "This Agreement is governed by the laws of the State of New York.",
        "Payment is due within thirty days.",
    ]
    index = BM25(passages)
    ranking = index.rank("governing law state")
    assert ranking[0][0] == 1 and ranking[0][1] > 0
    assert [i for i, _ in ranking[1:]] == [0, 2]  # equal scores keep document order


def test_score_pair_by_hand():
    text = "aaaa bbbb\ncccc dddd\neeee ffff\ngggg hhhh"
    chunks = [Chunk(0, 1, 0, 9), Chunk(1, 1, 10, 19), Chunk(2, 1, 20, 29), Chunk(3, 1, 30, 39)]
    spans = [(10, 14), (20, 29)]  # "cccc" in chunk 1, all of chunk 2
    ranking = [(0, 3.0), (2, 2.0), (3, 1.5), (1, 1.0)]
    m = score_pair(text, chunks, ranking, spans)
    assert m["first_relevant_rank"] == 2 and m["rr"] == 0.5
    assert m["relevant_ranks"] == [2, 4]
    assert (m["hit@1"], m["recall@1"], m["coverage@1"]) == (0, 0.0, 0.0)
    assert (m["hit@3"], m["recall@3"]) == (1, 0.5)
    assert m["coverage@3"] == pytest.approx(8 / 12)  # 8 of 12 non-space gold characters
    assert (m["recall@5"], m["coverage@5"]) == (1.0, 1.0)
    assert m["chance_hit@1"] == pytest.approx(2 / 4)  # 2 relevant chunks of 4
    assert m["chance_hit@3"] == 1.0  # any 3 of 4 chunks include a relevant one


def test_auroc():
    assert auroc([3, 4], [1, 2]) == 1.0
    assert auroc([1], [1]) == 0.5
    assert auroc([1, 3], [2]) == 0.5
    assert auroc([], [1]) is None


def test_queries_file_is_versioned_and_named_after_cuad_categories():
    version, queries = load_queries(DEFAULT_QUERIES)
    assert version >= 1
    assert len(queries) == 41
    for name in ("Governing Law", "Cap On Liability", "Termination For Convenience"):
        assert queries[name].startswith(f"{name}. ")


def test_evaluate_on_fixture(contracts):
    version, queries = load_queries(DEFAULT_QUERIES)
    rows = evaluate(contracts, queries, version, max_chars=800)
    assert len(rows) == len(contracts) * len(queries)
    by = {(r["doc_id"], r["category"]): r for r in rows}
    gov = by[(FERNWAY, "Governing Law")]
    assert gov["status"] == "present"
    assert gov["first_relevant_rank"] == 1 and gov["recall@1"] == 1.0
    top = gov["top"][0]
    text = contracts[0].text
    assert "governed by" in text[top["start"] : top["end"]]
    assert top["page"] > 1  # the clause is at the end of a multi-page contract
    # absent: no metrics, but a top-1 score; unlabelled: a category the file does not mark
    absent = by[(QUILLBROOK, "Cap On Liability")]
    assert absent["status"] == "absent" and "rr" not in absent and absent["top1_score"] >= 0
    assert by[(FERNWAY, "Audit Rights")]["status"] == "unlabelled"
    summary = summarize(rows)
    assert summary["contracts"] == 2
    gl = summary["categories"]["Governing Law"]
    assert (gl["present"], gl["absent"]) == (2, 0)
    cap = summary["categories"]["Cap On Liability"]
    assert (cap["present"], cap["absent"]) == (1, 1)
    assert summary["micro"]["unlabelled"] == 2 * (41 - 7)


def test_cli_is_deterministic(tmp_path, capsys):
    for run_id in ("a", "b"):
        retrieve_main(["--src", str(SRC), "--out", str(tmp_path), "--run-id", run_id])
    out = capsys.readouterr().out
    assert "| Governing Law | 2 | 0 |" in out
    for name in ("retrieval.jsonl", "summary.json", "summary.md"):
        assert (tmp_path / "a" / name).read_bytes() == (tmp_path / "b" / name).read_bytes()
    rows = [json.loads(line) for line in (tmp_path / "a" / "retrieval.jsonl").open()]
    present = [r for r in rows if r["status"] == "present"]
    # what a later explanation step reads back: contract, category, rank, page and range
    for r in present:
        assert r["title"] and r["category"] and r["gold"]
        for t in r["top"]:
            assert set(t) == {"index", "page", "start", "end", "rank", "score"}
    meta = json.loads((tmp_path / "a" / "summary.json").read_text())
    assert meta["config"]["query_version"] == 1 and meta["config"]["chunking"]["max_chars"] == 800


def test_docset_limits_to_imported_contracts(tmp_path):
    docset = tmp_path / "cuad"
    import_cuad(SRC, docset, "cuad@v1", max_pages=1)  # only the short contract
    picked = load_contracts(SRC, docset)
    assert [c.doc_id for c in picked] == [QUILLBROOK]
