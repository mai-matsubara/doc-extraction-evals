"""The Claude extractor, run against recorded API-shaped replies (no API calls).

``tests/fixtures/claude/recorded.jsonl`` holds replies written by hand in the
shape the Messages API returns, built from the gold labels with two deliberate
mistakes. They test request building, reply parsing, costs and batch handling,
not any model's accuracy.
"""

from __future__ import annotations

import json
from types import SimpleNamespace as NS

import pytest
from conftest import ROOT

from doc_extraction_evals import claude_cli
from doc_extraction_evals.claude import (
    ClaudeExtractor,
    OverBudget,
    Usage,
    cost_usd,
    estimate,
    guard,
)
from doc_extraction_evals.docset import DocSet
from doc_extraction_evals.doctext import pdf_pages
from doc_extraction_evals.extractors import DocInput, make_extractor
from doc_extraction_evals.report import summarize
from doc_extraction_evals.runner import main as eval_main
from doc_extraction_evals.runner import read_rows, run

RECORDED = ROOT / "tests" / "fixtures" / "claude" / "recorded.jsonl"


def _ns(x):
    if isinstance(x, dict):
        return NS(**{k: _ns(v) for k, v in x.items()})
    if isinstance(x, list):
        return [_ns(v) for v in x]
    return x


class RecordedClient:
    """Stands in for ``anthropic.Anthropic``: replays recorded replies by document."""

    def __init__(self, path=RECORDED, overrides=None):
        self.replies = {}
        for line in path.read_text().splitlines():
            rec = json.loads(line)
            self.replies[rec["doc_id"]] = rec["message"]
        self.replies.update(overrides or {})
        self.requests = []
        self.messages = NS(
            create=self._create,
            count_tokens=self._count,
            batches=NS(create=self._batch_create, retrieve=self._retrieve, results=self._results),
        )
        self.batch = None

    def _doc_id(self, kwargs):
        text = kwargs["messages"][0]["content"][-2].get("text", "")
        return next(d for d in self.replies if d in text)

    def _create(self, **kwargs):
        self.requests.append(kwargs)
        return _ns(self.replies[self._doc_id(kwargs)])

    def _count(self, **kwargs):
        return NS(input_tokens=len(json.dumps(kwargs)) // 4)

    def _batch_create(self, requests):
        self.batch = requests
        return NS(id="msgbatch_fixture")

    def _retrieve(self, batch_id):
        return NS(processing_status="ended")

    def _results(self, batch_id):
        out = []
        for r in self.batch:
            doc_id = self._doc_id(r["params"])
            out.append(
                _ns(
                    {
                        "custom_id": r["custom_id"],
                        "result": {"type": "succeeded", "message": self.replies[doc_id]},
                    }
                )
            )
        return out


class _DocIdInText(ClaudeExtractor):
    """Puts the doc id into the prompt so the recorded client can find its reply."""

    def content(self, doc):
        blocks = super().content(doc)
        blocks.insert(-1, {"type": "text", "text": f"doc: {doc.entry.doc_id}"})
        return blocks


@pytest.fixture
def three(dev):
    return [DocInput(e, dev.path(e), pdf_pages(dev.path(e))) for e in list(dev)[:3]]


def test_request_shape_text(pack, three):
    ex = ClaudeExtractor(pack, "haiku")
    req = ex.request(three[0])
    assert req["model"] == "claude-haiku-5-5"
    assert req["system"][0]["cache_control"] == {"type": "ephemeral"}
    assert "Do not compute or guess" in req["system"][0]["text"]
    fmt = req["output_config"]["format"]
    assert fmt["type"] == "json_schema" and "fields" in fmt["schema"]["properties"]
    assert req["output_config"]["effort"] == "low"
    content = req["messages"][0]["content"]
    assert content[0]["text"].startswith('<document>\n<page number="1">')
    assert "Kestrelton Analytics" in content[0]["text"]
    assert ex.name == "claude:haiku-5-5:text:described:low"


def test_request_shape_images_and_pdf(pack, dev):
    long = next(e for e in dev if e.pages > 1)
    doc = DocInput(long, dev.path(long), pdf_pages(dev.path(long)))
    images = ClaudeExtractor(pack, "haiku", input_mode="images").content(doc)
    assert sum(b["type"] == "image" for b in images) == long.pages
    assert images[1]["source"]["media_type"] == "image/png"
    both = ClaudeExtractor(pack, "haiku", input_mode="text+images").content(doc)
    assert {b["type"] for b in both} == {"text", "image"}
    pdf = ClaudeExtractor(pack, "sonnet", input_mode="pdf").content(doc)
    assert pdf[0]["type"] == "document" and pdf[0]["source"]["media_type"] == "application/pdf"


def test_make_extractor_parses_claude_specs(pack):
    ex = make_extractor("claude:sonnet:pdf:bare:medium", pack)
    assert (ex.model, ex.input_mode, ex.schema_style, ex.effort) == (
        "claude-sonnet-5-5",
        "pdf",
        "bare",
        "medium",
    )
    with pytest.raises(ValueError):
        ClaudeExtractor(pack, "some-other-model")


def test_recorded_run_scores_and_replays(pack, dev, tmp_path):
    client = RecordedClient()
    ex = _DocIdInText(pack, "haiku", client=client)
    out = run(pack, dev, ex, tmp_path, "rec", limit=3)
    _, fields, docs = read_rows(out)
    s = summarize(fields, docs)
    assert len(client.requests) == 3 and s["doc_errors"] == 0
    wrong = {(f["doc_id"], f["field"]): f for f in fields if f["outcome"] != "correct"}
    total = wrong[("inv-s7-0000", "total")]
    assert total["outcome"] == "incorrect" and total["error"] == "field_confusion"
    assert total["value_in_quote"] is False  # its quote shows the real total
    tax = wrong[("inv-s7-0002", "tax")]
    assert tax["outcome"] == "hallucination" and tax["quote_found"] is False
    # tokens and cost from the recorded usage
    expected = sum(
        cost_usd("claude-haiku-5-5", Usage(input_tokens=1800 + 100 * i, output_tokens=900))
        for i in range(3)
    )
    assert sum(d["cost_usd"] for d in docs) == pytest.approx(expected)
    # the run's predictions replay to the same scores
    again = run(
        pack, dev, make_extractor(f"replay:{out / 'predictions.jsonl'}"), tmp_path, "re", limit=3
    )
    _, f2, d2 = read_rows(again)
    s2 = summarize(f2, d2)
    assert s2["accuracy"] == s["accuracy"] and s2["cost_usd"] == pytest.approx(s["cost_usd"])


@pytest.mark.parametrize(
    ("override", "error"),
    [
        ({"stop_reason": "refusal", "stop_details": {"category": "cyber"}}, "refusal: cyber"),
        ({"stop_reason": "max_tokens"}, "truncated"),
        ({"content": [{"type": "text", "text": "{not json"}]}, "unparseable reply"),
        ({"content": [{"type": "thinking", "thinking": ""}]}, "no text block"),
    ],
)
def test_bad_replies_are_document_errors(pack, three, override, error):
    base = json.loads(RECORDED.read_text().splitlines()[0])["message"]
    ex = ClaudeExtractor(pack, "haiku")
    result = ex.parse(three[0], _ns({**base, **override}))
    assert result.error.startswith(error)
    assert result.prediction.fields == {}
    assert result.cost_usd > 0  # a failed reply is still paid for


def test_batch_round_trip_is_half_price(pack, three):
    client = RecordedClient()
    ex = _DocIdInText(pack, "haiku", client=client)
    requests, ids = ex.batch_requests(three)
    assert [r["custom_id"] for r in requests] == ["doc-00000", "doc-00001", "doc-00002"]
    client.batch = requests
    results = list(client.messages.batches.results("msgbatch_fixture"))
    results[1] = _ns(
        {"custom_id": "doc-00001", "result": {"type": "errored", "error": {"type": "api_error"}}}
    )
    by_doc = ex.collect_batch(results[:2], three, ids)
    assert by_doc["inv-s7-0000"].cost_usd == pytest.approx(
        cost_usd("claude-haiku-5-5", Usage(input_tokens=1800, output_tokens=900)) / 2
    )
    assert by_doc["inv-s7-0001"].error == "batch errored: api_error"
    assert by_doc["inv-s7-0002"].error == "batch: no result"


def test_estimates_and_guard(pack, three):
    ex = ClaudeExtractor(pack, "haiku", client=RecordedClient())
    rough = estimate(ex, three)
    counted = estimate(ex, three, count_tokens=True)
    assert not rough.counted and counted.counted
    assert 0 < rough.cost_usd < 0.01 and rough.output_tokens == 6_000
    assert estimate(ex, three, batch=True).cost_usd == pytest.approx(rough.cost_usd / 2)
    guard(rough, 1.0)
    with pytest.raises(OverBudget):
        guard(rough, 0.000_001)
    with pytest.raises(ValueError):
        estimate(ClaudeExtractor(pack, "haiku", input_mode="pdf"), three)


def test_long_prompt_price():
    short = cost_usd("claude-haiku-5-5", Usage(input_tokens=100_000))
    long = cost_usd("claude-haiku-5-5", Usage(input_tokens=100_001))
    assert short == pytest.approx(0.01) and long == pytest.approx(100_001 * 0.50 / 1e6)


def test_eval_cli_only_estimates_without_yes(dev_dir, tmp_path, capsys):
    eval_main(
        [
            "--docset",
            str(dev_dir),
            "--extractor",
            "claude:haiku:text",
            "--limit",
            "3",
            "--out",
            str(tmp_path),
        ]
    )
    out = capsys.readouterr().out
    assert "3 documents" in out and "add --yes to run" in out
    assert not any(tmp_path.iterdir())
    with pytest.raises(OverBudget):
        eval_main(["--docset", str(dev_dir), "--extractor", "claude:haiku", "--max-usd", "0"])


def test_batch_cli_submit_and_collect(dev_dir, tmp_path, monkeypatch, pack):
    client = RecordedClient()
    real = claude_cli.make_extractor

    def with_client(spec, p):
        ex = real(spec, p)
        return _DocIdInText(p, ex.model, input_mode=ex.input_mode, client=client)

    monkeypatch.setattr(claude_cli, "make_extractor", with_client)
    args = ["--docset", str(dev_dir), "--limit", "3", "--out", str(tmp_path / "b")]
    claude_cli.main(["submit", *args])  # no --yes: nothing submitted
    assert client.batch is None
    claude_cli.main(["submit", *args, "--yes"])
    info = json.loads((tmp_path / "b" / "batch.json").read_text())
    assert info["batch_id"] == "msgbatch_fixture" and len(info["ids"]) == 3
    claude_cli.main(["collect", str(tmp_path / "b")])
    lines = (tmp_path / "b" / "predictions.jsonl").read_text().splitlines()
    assert len(lines) == 3 and all(json.loads(x)["error"] is None for x in lines)
    DocSet(dev_dir)  # still readable


def test_run_stops_once_spending_passes_the_limit(pack, dev, tmp_path):
    ex = _DocIdInText(pack, "haiku", client=RecordedClient())
    one_doc = cost_usd("claude-haiku-5-5", Usage(input_tokens=1800, output_tokens=900))
    out = run(pack, dev, ex, tmp_path, "cap", limit=3, max_usd=one_doc * 0.5)
    meta, _, docs = read_rows(out)
    assert len(docs) == 1 and meta["stopped_early"] and meta["documents_run"] == 1


def test_run_stops_when_every_request_fails(pack, dev, tmp_path):
    class Broken:
        name, config = "broken", {}

        def extract(self, doc):
            raise RuntimeError("400 bad schema")

    meta, _, docs = read_rows(run(pack, dev, Broken(), tmp_path, "broken", limit=10))
    assert meta["stopped_early"] and len(docs) == 3


def test_recorded_haiku_run_rescores_offline(pack, dev, tmp_path):
    """The first real model run (Haiku 5.5, text, 60 dev documents), replayed."""
    rec = ROOT / "fixtures" / "replay" / "haiku-5-5-text-dev.jsonl"
    _, fields, docs = read_rows(run(pack, dev, make_extractor(f"replay:{rec}"), tmp_path, "h"))
    s = summarize(fields, docs)
    assert s["accuracy"] == pytest.approx(0.9952, abs=1e-3)
    assert s["header_accuracy"] == pytest.approx(0.9948, abs=1e-3)
    assert s["hallucination_rate"] == 0.0
    # 5 wrong values pass the evidence and consistency checks; the date rule stops one
    assert sum(f["accepted"] and f["outcome"] == "incorrect" for f in fields) == 4
    flagged = [f for f in fields if f["date_reading_ok"] is False]
    assert {(f["doc_id"], f["outcome"]) for f in flagged} >= {("inv-s7-0002", "incorrect")}
    assert s["cost_usd"] == pytest.approx(0.0567, abs=1e-4)


def _wrong_accepted(fields) -> int:
    return sum(f["accepted"] and f["outcome"] not in ("correct", "correct_absent") for f in fields)


def test_recorded_page_image_runs_rescore_offline(pack, dev, dev_dir, tmp_path):
    """Haiku 5.5 with page images, and on the scan-like copies (OCR text vs. images)."""
    from doc_extraction_evals.synth.scan import scan_docset

    rec = ROOT / "fixtures" / "replay"
    scan = DocSet(scan_docset(dev_dir, tmp_path / "scan", seed=7))
    cache = ROOT / "fixtures" / "ocr" / "invoices-dev-scan"
    cases = [
        ("text-images", dev, {}, 0.9995, 0, 0.9570),
        ("scan-ocr", scan, {"text_source": "ocr", "ocr_cache": cache}, 0.8996, 30, 0.8250),
        # quotes read from the image, checked against OCR text: loose matching
        # recovers 48 of 116 unfound quotes (auto-accept 88.2% with exact only)
        ("scan-images", scan, {"text_source": "ocr", "ocr_cache": cache}, 1.0, 0, 0.9049),
    ]
    for name, docset, kw, accuracy, wrong_accepted, auto_accept in cases:
        ex = make_extractor(f"replay:{rec / f'haiku-5-5-{name}-dev.jsonl'}")
        _, fields, docs = read_rows(run(pack, docset, ex, tmp_path, name, **kw))
        s = summarize(fields, docs)
        assert s["accuracy"] == pytest.approx(accuracy, abs=1e-3), name
        assert s["hallucination_rate"] == 0.0, name
        assert _wrong_accepted(fields) == wrong_accepted, name
        assert s["auto_accept_rate"] == pytest.approx(auto_accept, abs=1e-3), name


def test_output_cap_fits_long_invoices_without_streaming(pack):
    """About 250 output tokens per line item; the SDK requires streaming above ~21K."""
    from doc_extraction_evals.claude import MAX_TOKENS, ClaudeExtractor

    ex = ClaudeExtractor(pack, "haiku", client=object())
    assert ex.max_tokens == MAX_TOKENS
    assert 60 * 250 <= MAX_TOKENS <= 128_000 * 600 // 3600
