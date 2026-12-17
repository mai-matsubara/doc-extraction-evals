"""``dex-claude``: cost estimates and Message Batches runs for the Claude extractor.

    # expected cost; input tokens counted by the free count_tokens endpoint
    uv run dex-claude estimate --docset data/invoices-dev --extractor claude:haiku:text --count

    # half-price batch: submit, then collect when it has ended
    uv run dex-claude submit --docset data/invoices-dev --extractor claude:haiku:text --out reports/batches/haiku-text --yes
    uv run dex-claude collect reports/batches/haiku-text
    uv run dex-eval --docset data/invoices-dev --extractor replay:reports/batches/haiku-text/predictions.jsonl

Every command that calls the model refuses an estimate above ``--max-usd``
(default 1.00) and does nothing without ``--yes``. Synchronous runs go through
``dex-eval --extractor claude:...`` with the same guard.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from doc_extraction_evals.claude import ClaudeExtractor, estimate, guard
from doc_extraction_evals.docset import DocSet
from doc_extraction_evals.extractors import DocInput, make_extractor, replay_record
from doc_extraction_evals.pack import load_pack
from doc_extraction_evals.runner import _pages


def _setup(args: Any) -> tuple[ClaudeExtractor, list[DocInput]]:
    pack = load_pack(args.pack)
    extractor = make_extractor(args.extractor, pack)
    if not isinstance(extractor, ClaudeExtractor):
        raise SystemExit("--extractor must be claude:<model>[:<input_mode>[:<style>[:<effort>]]]")
    docset = DocSet(args.docset)
    entries = list(docset)[: args.limit] if args.limit else list(docset)
    docs = [
        DocInput(e, docset.path(e), _pages(docset, e, args.text_source, args.ocr_cache))
        for e in entries
    ]
    return extractor, docs


def cmd_estimate(args: Any) -> None:
    extractor, docs = _setup(args)
    est = estimate(
        extractor,
        docs,
        count_tokens=args.count or extractor.input_mode != "text",
        batch=args.batch,
        output_tokens_per_doc=args.output_tokens,
    )
    print(f"{extractor.name}{' (batch)' if args.batch else ''}: {est.line()}")


def cmd_submit(args: Any) -> None:
    extractor, docs = _setup(args)
    est = estimate(
        extractor,
        docs,
        count_tokens=extractor.input_mode != "text",
        batch=True,
        output_tokens_per_doc=args.output_tokens,
    )
    print(f"{extractor.name} (batch): {est.line()}")
    guard(est, args.max_usd)
    if not args.yes:
        print("estimate only; add --yes to submit")
        return
    requests, ids = extractor.batch_requests(docs)
    batch = extractor.client.messages.batches.create(requests=requests)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "batch.json").write_text(
        json.dumps(
            {
                "batch_id": batch.id,
                "pack": args.pack,
                "docset": args.docset,
                "extractor": args.extractor,
                "text_source": args.text_source,
                "ocr_cache": args.ocr_cache,
                "limit": args.limit,
                "ids": ids,
                "estimate_usd": round(est.cost_usd, 6),
            },
            indent=1,
        )
        + "\n"
    )
    print(f"submitted {batch.id}; wrote {out / 'batch.json'}")


def collect(extractor: ClaudeExtractor, docs: list[DocInput], info: dict, out: Path) -> Path | None:
    status = extractor.client.messages.batches.retrieve(info["batch_id"])
    if status.processing_status != "ended":
        print(f"{info['batch_id']}: {status.processing_status}; try again later")
        return None
    results = extractor.client.messages.batches.results(info["batch_id"])
    by_doc = extractor.collect_batch(results, docs, info["ids"])
    lines = [json.dumps(replay_record(d, extractor, r), default=str) for d, r in by_doc.items()]
    target = out / "predictions.jsonl"
    target.write_text("\n".join(sorted(lines)) + "\n")
    cost = sum(r.cost_usd for r in by_doc.values())
    errors = sum(r.error is not None for r in by_doc.values())
    print(f"wrote {target}: {len(by_doc)} documents, {errors} errors, ${cost:.4f}")
    return target


def cmd_collect(args: Any) -> None:
    out = Path(args.batch_dir)
    info = json.loads((out / "batch.json").read_text())
    ns = argparse.Namespace(
        pack=info["pack"],
        extractor=info["extractor"],
        docset=info["docset"],
        limit=info["limit"],
        text_source=info["text_source"],
        ocr_cache=info["ocr_cache"],
    )
    extractor, docs = _setup(ns)
    collect(extractor, docs, info, out)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--pack", default="invoices")
        p.add_argument("--docset", default="data/invoices-dev")
        p.add_argument("--extractor", default="claude:haiku:text")
        p.add_argument("--limit", type=int)
        p.add_argument("--text-source", choices=["pdf", "ocr"], default="pdf")
        p.add_argument("--ocr-cache")
        p.add_argument(
            "--output-tokens",
            type=int,
            default=2_000,
            help="assumed output tokens per document, thinking included",
        )

    e = sub.add_parser("estimate", help="expected cost of a run")
    common(e)
    e.add_argument("--count", action="store_true", help="count input tokens with the API (free)")
    e.add_argument("--batch", action="store_true", help="price as a batch (half price)")
    e.set_defaults(func=cmd_estimate)

    s = sub.add_parser("submit", help="submit a Message Batches run")
    common(s)
    s.add_argument("--out", required=True, help="folder for batch.json and later predictions")
    s.add_argument("--max-usd", type=float, default=1.0)
    s.add_argument("--yes", action="store_true")
    s.set_defaults(func=cmd_submit)

    c = sub.add_parser("collect", help="write predictions.jsonl once the batch has ended")
    c.add_argument("batch_dir")
    c.set_defaults(func=cmd_collect)

    args = ap.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
