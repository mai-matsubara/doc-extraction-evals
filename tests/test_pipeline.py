"""End to end without an API: runner, report, gate, replay, CLI, schema, tracing."""

from __future__ import annotations

import json

import pytest
from conftest import ROOT, SPANS

from doc_extraction_evals.cli import inspect
from doc_extraction_evals.extractors import (
    OracleExtractor,
    PerturbedOracle,
    ReplayExtractor,
    RuleExtractor,
)
from doc_extraction_evals.gate import gate
from doc_extraction_evals.pack import load_pack
from doc_extraction_evals.prompting import instructions, output_schema
from doc_extraction_evals.report import render_report, summarize
from doc_extraction_evals.runner import read_rows, run


@pytest.fixture(scope="module")
def runs(pack, dev, tmp_path_factory):
    out = tmp_path_factory.mktemp("runs")
    return {
        name: read_rows(run(pack, dev, ex, out, run_id=name))
        for name, ex in {
            "oracle": OracleExtractor(),
            "rules": RuleExtractor(),
            "perturbed": PerturbedOracle(seed=1, rate=0.15),
        }.items()
    }


def test_oracle_scores_perfectly(runs):
    _, fields, docs = runs["oracle"]
    s = summarize(fields, docs)
    assert s["accuracy"] == 1.0 and s["docs_fully_correct"] == 1.0
    assert s["quote_found_rate"] == 1.0 and s["hallucination_rate"] == 0.0
    assert all(r["location_match"] is not False for r in fields)


def test_rules_baseline_is_stable(runs):
    """The free baseline is deterministic; this pins it so scorer changes show up."""
    _, fields, docs = runs["rules"]
    s = summarize(fields, docs)
    assert s["accuracy"] == pytest.approx(0.9637, abs=1e-3)
    assert s["hallucination_rate"] == 0.0
    by_field = {}
    for r in fields:
        by_field.setdefault(r["field_group"], []).append(
            r["outcome"] in ("correct", "correct_absent")
        )
    # Same-line label rules cannot read the modern template's stacked labels.
    assert sum(by_field["invoice_number"]) == 20
    assert all(by_field["total"])


def test_perturbed_mistakes_are_caught(runs):
    _, fields, docs = runs["perturbed"]
    applied = [m for d in docs for m in d["meta"]["mistakes"]]
    errors = {r["error"] for r in fields if r["error"]}
    assert any(m.startswith("invent") for m in applied) and "hallucination" in errors
    assert any(m.startswith("drop") for m in applied) and "omission" in errors
    if "swap_total_subtotal" in applied:
        assert "field_confusion" in errors
    s = summarize(fields, docs)
    assert s["hallucination_rate"] > 0.05


def test_routing_levels_reduce_accepted_errors(runs, pack):
    meta, fields, docs = runs["perturbed"]
    text = render_report(pack, meta, fields, docs)
    table = text.split("## Review routing")[1].split("## Cost")[0]
    wrong = [
        int(line.rsplit("|", 2)[1])
        for line in table.splitlines()
        if line.startswith(("| accept", "| +"))
    ]
    assert len(wrong) == 5
    assert wrong == sorted(wrong, reverse=True) and wrong[-1] < wrong[0]
    assert wrong[-1] == 0  # the two day/month swaps are caught by the date rule
    assert "test the harness, not any model" in text


def test_gate_passes_identical_runs_and_fails_a_regression(runs):
    _, of, od = runs["oracle"]
    _, pf, pd = runs["perturbed"]
    assert gate(of, of, od).passed
    bad = gate(of, pf, pd)
    assert not bad.passed
    assert any("hallucination" in f for f in bad.failures)
    assert bad.new_failures


def test_gate_requires_complete_runs(runs):
    _, of, od = runs["oracle"]
    docs = [dict(d) for d in od]
    docs[0]["error"] = "timeout"
    result = gate(of, of, docs)
    assert not result.passed and "re-run" in result.failures[0]


def test_replay_of_recorded_predictions(pack, dev, tmp_path):
    ex = ReplayExtractor(ROOT / "fixtures/replay/simulated-sample.jsonl")
    _, fields, docs = read_rows(run(pack, dev, ex, tmp_path, run_id="replay", limit=12))
    recorded = {d["doc_id"] for d in docs if not d["error"]}
    assert len(recorded) == 9
    assert [d for d in docs if d["error"]] and all(
        d["error"] == "no recorded prediction" for d in docs if d["error"]
    )
    assert sum(d["input_tokens"] for d in docs) == 9000
    assert summarize(fields, docs)["cost_usd"] == pytest.approx(0.0018)


def test_cli_inspect_needs_no_gold(pack, dev):
    e = next(x for x in dev if x.doc_type == "invoice" and "template:classic" in x.tags)
    out = inspect(pack, "invoice", dev.path(e), "rules")
    assert out["accepted"] > 0
    names = {f["field"]: f for f in out["fields"]}
    assert names["total"]["decision"] == "accept"
    assert out["checks"]["sum(line_items.amount) = subtotal"]["passed"] == 1


def test_output_schema_styles(pack):
    bare = output_schema(pack.doc_type("invoice"), "bare")
    described = output_schema(pack.doc_type("invoice"), "described")
    fields = described["properties"]["fields"]["properties"]
    assert set(fields) == set(pack.doc_type("invoice").fields)
    assert "description" in fields["due_date"]["properties"]["value"]
    assert (
        "description"
        not in bare["properties"]["fields"]["properties"]["due_date"]["properties"]["value"]
    )
    assert fields["tax"]["required"] == ["value", "page", "quote"]
    assert "anyOf" not in json.dumps(described)  # structured outputs allow few unions
    text = json.dumps(described)
    for unsupported in ("minimum", "maximum", "pattern", "minLength", "maxLength"):
        assert f'"{unsupported}"' not in text  # structured outputs reject these
    assert "line_items" in described["required"]
    json.dumps(described)  # serialisable
    assert "Do not compute or guess" in instructions(pack, "receipt")


def test_tracing_one_trace_per_document(pack, dev, tmp_path):
    SPANS.clear()
    _, fields, docs = read_rows(run(pack, dev, RuleExtractor(), tmp_path, run_id="t", limit=3))
    spans = SPANS.get_finished_spans()
    roots = [s for s in spans if s.name == "extract_document"]
    assert len(roots) == 3
    assert {s.name for s in spans} >= {"read_text", "extract", "score"}
    assert {d["trace_id"] for d in docs} == {format(s.context.trace_id, "032x") for s in roots}
    assert all(r["trace_id"] for r in fields)


def test_pack_validation_rejects_unknown_check_fields(tmp_path):
    bad = (
        (ROOT / "packs/invoices/pack.yaml")
        .read_text()
        .replace("equals: subtotal}", "equals: sub_total}")
    )
    (tmp_path / "pack.yaml").write_text(bad)
    with pytest.raises(ValueError, match="unknown fields"):
        load_pack(tmp_path)
