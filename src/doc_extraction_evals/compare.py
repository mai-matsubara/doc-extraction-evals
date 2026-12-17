"""Typed comparison of one predicted value with one gold value (ADR-0003).

``same_value`` answers "is the prediction right?" and ``value_in_text`` answers
"does the quoted evidence actually contain this value?". Both dispatch on the
pack's field type, so a new pack gets correct comparison for free as long as it
uses the existing types.
"""

from __future__ import annotations

from collections import Counter
from decimal import Decimal
from typing import Any

from doc_extraction_evals import normalize as n
from doc_extraction_evals.pack import FieldSpec, Tolerances


class Unparseable(ValueError):
    """The prediction cannot be read as the field's type."""


def canonical(spec: FieldSpec, value: Any) -> Any:
    """The comparable form of ``value``; raises :class:`Unparseable`."""
    t = spec.type
    if t in ("money", "number"):
        d = n.parse_decimal(value)
        if d is None:
            raise Unparseable(f"not a number: {value!r}")
        return abs(d) if t == "money" else d
    if t == "date":
        d = n.parse_date(value)
        if d is None:
            raise Unparseable(f"not an unambiguous date: {value!r}")
        return d
    if t == "currency":
        c = n.parse_currency(value)
        if c is None:
            raise Unparseable(f"not a currency: {value!r}")
        return c
    if t == "bool":
        b = n.parse_bool(value)
        if b is None:
            raise Unparseable(f"not a boolean: {value!r}")
        return b
    if t == "enum":
        v = n.fold(str(value))
        if v not in {n.fold(x) for x in spec.values or []}:
            raise Unparseable(f"not one of {spec.values}: {value!r}")
        return v
    if t == "name":
        return n.norm_name(value)
    if t == "id":
        return n.norm_id(value)
    return n.norm_text(value)


def token_f1(a: str, b: str) -> float:
    """SQuAD-style token F1 between two normalized texts."""
    ta, tb = a.split(), b.split()
    if not ta or not tb:
        return 0.0
    common = Counter(ta) & Counter(tb)
    same = sum(common.values())
    if same == 0:
        return 0.0
    precision, recall = same / len(tb), same / len(ta)
    return 2 * precision * recall / (precision + recall)


def same_value(spec: FieldSpec, gold: Any, pred: Any, tol: Tolerances) -> bool:
    """True if ``pred`` equals ``gold`` for this field type. Raises Unparseable for pred.

    ``clause`` fields hold a span of contract text. Gold may list several
    acceptable spans; a prediction is right if its token F1 with any of them
    reaches ``tol.clause_f1``.
    """
    if spec.type == "clause":
        p = n.norm_text(pred)
        golds = gold if isinstance(gold, list) else [gold]
        return any(token_f1(n.norm_text(g), p) >= tol.clause_f1 for g in golds)
    g = canonical(spec, gold)
    p = canonical(spec, pred)
    if spec.type == "money":
        return abs(g - p) <= Decimal(str(tol.money_abs))
    if spec.type == "number":
        return abs(g - p) <= max(abs(g), Decimal(1)) * Decimal(str(tol.number_rel))
    return g == p


def value_in_text(spec: FieldSpec, value: Any, text: str, tol: Tolerances) -> bool:
    """True if ``text`` (an evidence quote) visibly contains ``value``."""
    try:
        v = canonical(spec, value)
    except Unparseable:
        return False
    t = spec.type
    if t in ("money", "number"):
        limit = (
            Decimal(str(tol.money_abs)) if t == "money" else abs(v) * Decimal(str(tol.number_rel))
        )
        return any(abs(abs(v) - a) <= limit for a in n.amounts_in(text))
    if t == "date":
        return v in n.date_candidates(text)
    if t == "currency":
        return n.parse_currency(text) == v or v in text.upper()
    if t == "bool":
        return True
    if t == "enum":
        return str(v) in n.fold(text)
    if t == "name":
        return bool(v) and v in n.norm_text(text)
    if t == "id":
        return bool(v) and v in n.squash(text)
    return bool(v) and v in n.norm_text(text)
