"""Consistency checks between extracted values (ADR-0005).

Checks need no gold labels: "line amounts add up to the subtotal" can be tested
on any prediction. That makes them usable twice: as a signal for routing a
field to human review, and as a monitor on documents nobody has labelled.

A check is skipped (``None``) when the value it must equal is missing, or when
every term is missing. Missing optional terms (no discount, no shipping) count
as zero.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal

from doc_extraction_evals.docset import Prediction
from doc_extraction_evals.normalize import parse_decimal
from doc_extraction_evals.pack import CheckSpec, DocTypeSpec, Tolerances


@dataclass
class CheckResult:
    name: str
    passed: bool | None  # None = skipped
    fields: list[str] = field(default_factory=list)  # field paths the check covers
    detail: str = ""


def _num(pred: Prediction, name: str) -> Decimal | None:
    f = pred.fields.get(name)
    return abs(d) if f is not None and (d := parse_decimal(f.value)) is not None else None


def _line_num(item: dict, name: str) -> Decimal | None:
    f = item.get(name)
    return abs(d) if f is not None and (d := parse_decimal(f.value)) is not None else None


def run_checks(spec: DocTypeSpec, pred: Prediction, tol: Tolerances) -> list[CheckResult]:
    limit = Decimal(str(tol.money_abs))
    out: list[CheckResult] = []
    items = pred.line_items or []
    for check in spec.checks:
        out.extend(_run(check, pred, items, limit))
    return out


def _run(
    check: CheckSpec, pred: Prediction, items: list[dict], limit: Decimal
) -> list[CheckResult]:
    if check.kind == "product":
        results = []
        for i, item in enumerate(items):
            factors = [_line_num(item, f) for f in check.factors or []]
            target = _line_num(item, check.equals)
            paths = [f"line_items[{i}].{f}" for f in [*(check.factors or []), check.equals]]
            if target is None or any(f is None for f in factors):
                results.append(CheckResult(check.name, None, paths))
                continue
            prod = Decimal(1)
            for f in factors:
                prod *= f
            # Rounding to cents happens per line, so allow one cent per line.
            ok = abs(prod - target) <= limit
            results.append(CheckResult(check.name, ok, paths, f"{prod} vs {target}"))
        return results
    if check.kind == "sum":
        prefix, _, sub = (check.items or "").partition(".")
        target = _num(pred, check.equals)
        if prefix != "line_items" or target is None or not items:
            return [CheckResult(check.name, None, [check.equals])]
        values = [_line_num(item, sub) for item in items]
        paths = [f"line_items[{i}].{sub}" for i in range(len(items))] + [check.equals]
        if any(v is None for v in values):
            return [CheckResult(check.name, None, paths)]
        total = sum(values, Decimal(0))
        ok = abs(total - target) <= limit * max(1, len(values))
        return [CheckResult(check.name, ok, paths, f"{total} vs {target}")]
    target = _num(pred, check.equals)
    terms = {name: _num(pred, name) for name in check.terms or {}}
    paths = [*terms, check.equals]
    if target is None or all(v is None for v in terms.values()):
        return [CheckResult(check.name, None, paths)]
    total = sum(
        (Decimal(str(w)) * (terms[name] or 0) for name, w in (check.terms or {}).items()),
        Decimal(0),
    )
    ok = abs(total - target) <= limit * 2
    return [CheckResult(check.name, ok, paths, f"{total} vs {target}")]


def field_check_status(results: list[CheckResult]) -> dict[str, bool]:
    """Per field path: False if any check covering it failed, True if all that ran passed."""
    status: dict[str, bool] = {}
    for r in results:
        if r.passed is None:
            continue
        for path in r.fields:
            status[path] = status.get(path, True) and r.passed
    return status
