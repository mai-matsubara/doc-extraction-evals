"""``dex-gate``: compare a candidate run with a baseline run on the same documents.

The gate fails (exit code 1) when any of these hold:

1. **More hallucinations**: the rate of values invented for fields the document
   does not contain rose by more than ``--max-hallucination-rise``. This is the
   failure a reviewer is least likely to catch, so it has its own limit.
2. **Accuracy drop**: field accuracy fell by more than ``--max-accuracy-drop``.
3. **New failures**: more than ``--max-new-failures`` fields that were right in
   the baseline are wrong now.
4. **Weaker evidence**: the share of predicted values whose quote is found on
   the page fell by more than ``--max-grounding-drop``. Routing depends on it.
5. **Incomplete**: the candidate has documents that errored. Those say nothing
   about the change, so the gate asks for a re-run instead of scoring them.

Only fields present in both runs are compared. Limits are deliberately loose
until repeated model runs show how much results move between identical runs
(ADR-0007).
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass, field
from pathlib import Path

from doc_extraction_evals.report import CORRECT, summarize


@dataclass
class GateResult:
    passed: bool
    baseline: dict
    candidate: dict
    failures: list[str] = field(default_factory=list)
    new_failures: list[str] = field(default_factory=list)
    fixed: list[str] = field(default_factory=list)

    def to_markdown(self) -> str:
        def pct(x: float | None) -> str:
            return "n/a" if x is None else f"{100 * x:.1f}%"

        b, c = self.baseline, self.candidate
        lines = [
            f"## Regression gate: {'PASS' if self.passed else 'FAIL'}",
            "",
            "| metric | baseline | candidate |",
            "|---|---|---|",
        ]
        for key in (
            "accuracy",
            "hallucination_rate",
            "omission_rate",
            "quote_found_rate",
            "auto_accept_rate",
            "accepted_accuracy",
        ):
            lines.append(f"| {key} | {pct(b[key])} | {pct(c[key])} |")
        lines += [
            "",
            f"- fields compared: {c['fields']}",
            f"- newly wrong: {len(self.new_failures)}, newly right: {len(self.fixed)}",
        ]
        lines += [f"- FAIL: {f}" for f in self.failures]
        if self.new_failures:
            lines += ["", "Newly wrong (first 20):", *[f"- `{k}`" for k in self.new_failures[:20]]]
        return "\n".join(lines)


def gate(
    base_fields: list[dict],
    cand_fields: list[dict],
    cand_docs: list[dict],
    *,
    max_accuracy_drop: float = 0.02,
    max_hallucination_rise: float = 0.01,
    max_new_failures: int = 5,
    max_grounding_drop: float = 0.05,
) -> GateResult:
    def key(r: dict) -> str:
        return f"{r['doc_id']}:{r['field']}"

    base = {key(r): r for r in base_fields}
    cand = {key(r): r for r in cand_fields}
    common = sorted(base.keys() & cand.keys())
    b_rows = [base[k] for k in common]
    c_rows = [cand[k] for k in common]
    docs_b = {r["doc_id"] for r in b_rows}
    bs = summarize(b_rows, [{"doc_id": d} for d in docs_b])
    cs = summarize(c_rows, [d for d in cand_docs if d["doc_id"] in docs_b])
    new_fail = [
        k for k in common if base[k]["outcome"] in CORRECT and cand[k]["outcome"] not in CORRECT
    ]
    fixed = [
        k for k in common if base[k]["outcome"] not in CORRECT and cand[k]["outcome"] in CORRECT
    ]
    failures = []

    def drop(name: str) -> float:
        return (bs[name] or 0) - (cs[name] or 0)

    if cs["doc_errors"]:
        failures.append(f"{cs['doc_errors']} candidate documents errored; re-run before gating")
    if -drop("hallucination_rate") > max_hallucination_rise:
        failures.append(
            f"hallucination rate rose by {-drop('hallucination_rate'):.3f} "
            f"(limit {max_hallucination_rise})"
        )
    if drop("accuracy") > max_accuracy_drop:
        failures.append(f"accuracy fell by {drop('accuracy'):.3f} (limit {max_accuracy_drop})")
    if len(new_fail) > max_new_failures:
        failures.append(f"{len(new_fail)} fields newly wrong (limit {max_new_failures})")
    if drop("quote_found_rate") > max_grounding_drop:
        failures.append(
            f"grounded-quote rate fell by {drop('quote_found_rate'):.3f} "
            f"(limit {max_grounding_drop})"
        )
    return GateResult(not failures, bs, cs, failures, new_fail, fixed)


def main(argv: list[str] | None = None) -> None:
    from doc_extraction_evals.runner import read_rows

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("baseline", help="baseline run folder")
    ap.add_argument("candidate", help="candidate run folder")
    ap.add_argument("--max-accuracy-drop", type=float, default=0.02)
    ap.add_argument("--max-hallucination-rise", type=float, default=0.01)
    ap.add_argument("--max-new-failures", type=int, default=5)
    ap.add_argument("--max-grounding-drop", type=float, default=0.05)
    ap.add_argument("--markdown", type=Path, help="also write the result here")
    args = ap.parse_args(argv)
    _, bf, _ = read_rows(args.baseline)
    _, cf, cd = read_rows(args.candidate)
    result = gate(
        bf,
        cf,
        cd,
        max_accuracy_drop=args.max_accuracy_drop,
        max_hallucination_rise=args.max_hallucination_rise,
        max_new_failures=args.max_new_failures,
        max_grounding_drop=args.max_grounding_drop,
    )
    text = result.to_markdown()
    print(text)
    if args.markdown:
        args.markdown.write_text(text + "\n")
    sys.exit(0 if result.passed else 1)


if __name__ == "__main__":
    main()
