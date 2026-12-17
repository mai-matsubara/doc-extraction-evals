"""``dex-report``: a Markdown report for one run, and the summary numbers the gate uses.

Sections: headline numbers; accuracy by document type, field and trap tag;
failure categories; evidence; consistency checks; the review-routing table (how
much can be accepted automatically at each policy level, and how accurate the
accepted part is); cost and time.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

from doc_extraction_evals.pack import Pack, RoutingPolicy, load_pack
from doc_extraction_evals.routing import ROUTING_LEVELS, accepted

CORRECT = {"correct", "correct_absent"}


def rate(rows: Iterable[dict], pred: Callable[[dict], bool]) -> tuple[float | None, int]:
    rows = list(rows)
    return (sum(pred(r) for r in rows) / len(rows) if rows else None), len(rows)


def summarize(
    fields: list[dict], docs: list[dict], policy: RoutingPolicy | None = None
) -> dict[str, Any]:
    """Headline numbers for a run. Used by the report and the gate."""
    policy = policy or RoutingPolicy()
    gold_null = [r for r in fields if r["gold"] is None]
    gold_value = [r for r in fields if r["gold"] is not None]
    with_value = [r for r in fields if r["pred"] is not None]
    acc_rows = [r for r in fields if accepted(r, policy)]
    return {
        "fields": len(fields),
        "documents": len(docs),
        "accuracy": rate(fields, lambda r: r["outcome"] in CORRECT)[0],
        "header_accuracy": rate(
            [r for r in fields if not r["field"].startswith("line_items")],
            lambda r: r["outcome"] in CORRECT,
        )[0],
        "docs_fully_correct": _docs_fully_correct(fields),
        "omission_rate": rate(gold_value, lambda r: r["outcome"] == "omission")[0],
        "hallucination_rate": rate(gold_null, lambda r: r["outcome"] == "hallucination")[0],
        "quote_found_rate": rate(with_value, lambda r: bool(r["quote_found"]))[0],
        "auto_accept_rate": len(acc_rows) / len(fields) if fields else None,
        "accepted_accuracy": rate(acc_rows, lambda r: r["outcome"] in CORRECT)[0],
        "doc_errors": sum(1 for d in docs if d.get("error")),
        "cost_usd": round(sum(d.get("cost_usd") or 0 for d in docs), 6),
    }


def _docs_fully_correct(fields: list[dict]) -> float | None:
    by_doc: dict[str, bool] = {}
    for r in fields:
        by_doc[r["doc_id"]] = by_doc.get(r["doc_id"], True) and r["outcome"] in CORRECT
    return sum(by_doc.values()) / len(by_doc) if by_doc else None


def _pct(x: float | None) -> str:
    return "n/a" if x is None else f"{100 * x:.1f}%"


def _table(header: list[str], rows: list[list[Any]]) -> list[str]:
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return out


def _by(fields: list[dict], key: Callable[[dict], Iterable[str]]) -> list[list[Any]]:
    groups: dict[str, list[dict]] = defaultdict(list)
    for r in fields:
        for k in key(r):
            groups[k].append(r)
    rows = []
    for k in sorted(groups):
        g = groups[k]
        c = Counter(r["outcome"] for r in g)
        rows.append(
            [
                k,
                len(g),
                _pct(rate(g, lambda r: r["outcome"] in CORRECT)[0]),
                c["incorrect"],
                c["omission"],
                c["hallucination"],
            ]
        )
    return rows


def render_report(pack: Pack, meta: dict[str, Any], fields: list[dict], docs: list[dict]) -> str:
    s = summarize(fields, docs, pack.routing)
    lines = [
        f"# Run `{meta['run_id']}`",
        "",
        f"- extractor: `{meta['extractor']}` {meta.get('config') or ''}",
        f"- pack: `{meta['pack']}`, documents: {s['documents']}, scored fields: {s['fields']}",
        (
            f"- field accuracy: **{_pct(s['accuracy'])}** "
            f"(header fields {_pct(s['header_accuracy'])}; "
            f"documents with every field right {_pct(s['docs_fully_correct'])})"
        ),
        f"- omissions (gold has a value, prediction is null): {_pct(s['omission_rate'])}",
        f"- hallucinations (gold is null, prediction has a value): {_pct(s['hallucination_rate'])}",
        f"- predicted values whose quote is found on the page: {_pct(s['quote_found_rate'])}",
        (
            f"- auto-accepted under the pack policy: {_pct(s['auto_accept_rate'])}, "
            f"accuracy of accepted fields: {_pct(s['accepted_accuracy'])}"
        ),
        f"- documents with extractor errors: {s['doc_errors']}",
        "",
    ]
    if str(meta["extractor"]).startswith(("oracle", "perturbed")):
        lines += [
            "> This extractor reads the gold labels. Its numbers test the harness, not any model.",
            "",
        ]
    head = ["group", "fields", "accuracy", "incorrect", "omission", "hallucination"]
    lines += ["## By document type", "", *_table(head, _by(fields, lambda r: [r["doc_type"]])), ""]
    lines += ["## By field", "", *_table(head, _by(fields, lambda r: [r["field_group"]])), ""]
    lines += [
        "## By trap tag",
        "",
        "All fields of the documents that carry the tag.",
        "",
        *_table(
            head, _by(fields, lambda r: [t for t in r["tags"] if not t.startswith("template:")])
        ),
        "",
    ]
    errors = Counter(r["error"] for r in fields if r["error"])
    lines += [
        "## Failure categories",
        "",
        *_table(["category", "fields"], [[k, v] for k, v in errors.most_common()]),
        "",
    ]
    with_value = [r for r in fields if r["pred"] is not None]
    located = [r for r in with_value if r["location_match"] is not None]
    found = rate(with_value, lambda r: bool(r["quote_found"]))[0]
    in_quote = rate(with_value, lambda r: bool(r["value_in_quote"]))[0]
    at_gold = rate(located, lambda r: bool(r["location_match"]))[0]
    lines += [
        "## Evidence",
        "",
        f"- quote found on the claimed page: {_pct(found)}",
        f"- value appears in the quote: {_pct(in_quote)}",
        (
            f"- quote overlaps the gold position: {_pct(at_gold)} "
            f"(of {len(located)} fields with a gold position)"
        ),
        "",
    ]
    checks = [c for d in docs for c in d.get("checks", [])]
    by_check: dict[str, Counter] = defaultdict(Counter)
    for c in checks:
        by_check[c["name"]][{True: "pass", False: "fail", None: "skipped"}[c["passed"]]] += 1
    lines += [
        "## Consistency checks",
        "",
        *_table(
            ["check", "pass", "fail", "skipped"],
            [[k, v["pass"], v["fail"], v["skipped"]] for k, v in sorted(by_check.items())],
        ),
        "",
    ]
    route_rows = []
    for name, pol in ROUTING_LEVELS:
        acc = [r for r in fields if accepted(r, pol)]
        wrong = sum(1 for r in acc if r["outcome"] not in CORRECT)
        route_rows.append(
            [
                name,
                _pct(len(acc) / len(fields) if fields else None),
                _pct(rate(acc, lambda r: r["outcome"] in CORRECT)[0]),
                wrong,
            ]
        )
    lines += [
        "## Review routing",
        "",
        (
            "Each level accepts a field automatically only if it passes every test so far; "
            "everything else goes to a person. Null predictions always go to review here."
        ),
        "",
        *_table(
            ["policy", "auto-accepted", "accuracy of accepted", "wrong but accepted"], route_rows
        ),
        "",
    ]
    lat = sorted(d["latency_ms"] for d in docs if d.get("latency_ms") is not None)
    tokens_in = sum(d.get("input_tokens") or 0 for d in docs)
    tokens_out = sum(d.get("output_tokens") or 0 for d in docs)
    lines += _cascade_section(docs)
    lines += [
        "## Cost and time",
        "",
        f"- input tokens: {tokens_in}, output tokens: {tokens_out}, cost: ${s['cost_usd']:.4f}",
        f"- cost per document: ${s['cost_usd'] / max(1, len(docs)):.5f}"
        + (
            f" (${s['cost_usd'] / 2 / max(1, len(docs)):.5f} at Batch API prices, half)"
            if s["cost_usd"]
            else ""
        ),
        f"- latency per document: median {lat[len(lat) // 2]:.1f} ms, max {lat[-1]:.1f} ms"
        if lat
        else "- latency: n/a",
        "",
    ]
    return "\n".join(lines)


def cascade_stages(docs: list[dict]) -> list[dict[str, Any]] | None:
    """Per stage: documents that reached it, were settled there, and what it cost."""
    trails = [d["meta"]["cascade"] for d in docs if (d.get("meta") or {}).get("cascade")]
    if not trails:
        return None
    out: list[dict[str, Any]] = []
    for i in range(max(len(t) for t in trails)):
        here = [t[i] for t in trails if len(t) > i]
        out.append(
            {
                "stage": i + 1,
                "extractor": here[0]["extractor"],
                "reached": len(here),
                "settled": sum(1 for x in here if not x["reasons"]),
                "cost_usd": round(sum(x["cost_usd"] or 0 for x in here), 6),
            }
        )
    return out


def _cascade_section(docs: list[dict]) -> list[str]:
    stages = cascade_stages(docs)
    if not stages:
        return []
    unsettled = sum(1 for d in docs if not d["meta"].get("settled", True))
    reasons: dict[str, int] = {}
    for d in docs:
        for step in d["meta"]["cascade"]:
            for r in step["reasons"]:
                kind = r.split(":")[0]
                reasons[kind] = reasons.get(kind, 0) + 1
    lines = [
        "## Cascade",
        "",
        (
            "A document goes to the next stage only when the gold-free checks doubt the "
            "current stage's output (ADR-0012)."
        ),
        "",
    ]
    lines += _table(
        ["stage", "extractor", "documents reaching it", "settled there", "cost"],
        [
            [x["stage"], f"`{x['extractor']}`", x["reached"], x["settled"], f"${x['cost_usd']:.4f}"]
            for x in stages
        ],
    )
    lines += [
        "",
        (
            "- documents still doubted after the last stage "
            f"(their doubtful fields go to review): {unsettled}"
        ),
        "- reasons for escalating, counted per field and stage: "
        + (
            ", ".join(f"{k} {v}" for k, v in sorted(reasons.items(), key=lambda kv: -kv[1]))
            or "none"
        ),
        "",
    ]
    return lines


def main(argv: list[str] | None = None) -> None:
    from doc_extraction_evals.runner import read_rows

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("run_dir")
    ap.add_argument("--pack", default="invoices")
    args = ap.parse_args(argv)
    meta, fields, docs = read_rows(args.run_dir)
    text = render_report(load_pack(args.pack), meta, fields, docs)
    (Path(args.run_dir) / "report.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
