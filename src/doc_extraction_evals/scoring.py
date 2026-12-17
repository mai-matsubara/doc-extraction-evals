"""Score one prediction against gold, field by field (ADR-0003, ADR-0004, ADR-0005).

Each field yields one :class:`FieldRow` with three independent judgements:

1. **Value outcome** – ``correct``, ``incorrect``, ``omission`` (gold has a value,
   prediction is null), ``hallucination`` (gold is null, prediction has a value)
   or ``correct_absent`` (both null).
2. **Evidence** – is the quoted text on the claimed page, does it contain the
   value, and does it sit where the gold value is printed.
3. **Routing** – would the pack's policy accept this field automatically, or
   send it to a person. Routing uses only what is available without gold
   (evidence found, value in quote, consistency checks), so it can run in
   production; scoring then tells us how good those decisions were.

Line items are aligned to gold lines by their key field before scoring.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from difflib import SequenceMatcher
from typing import Any

from doc_extraction_evals import compare
from doc_extraction_evals import normalize as n
from doc_extraction_evals.checks import CheckResult, field_check_status, run_checks
from doc_extraction_evals.docset import Evidence, GoldDoc, GoldField, PredField, Prediction
from doc_extraction_evals.doctext import PageText, find_quote, find_quote_loose, overlap_ratio
from doc_extraction_evals.normalize import norm_text
from doc_extraction_evals.pack import FieldSpec, Pack, RoutingPolicy
from doc_extraction_evals.routing import accepted

OUTCOMES = ("correct", "incorrect", "omission", "hallucination", "correct_absent")
LOCATION_MIN_OVERLAP = 0.5


@dataclass
class FieldRow:
    doc_id: str
    doc_type: str
    field: str  # path, e.g. total or line_items[2].amount
    field_group: str  # e.g. total or line_items.amount
    field_type: str
    required: bool
    gold: Any
    pred: Any
    outcome: str
    error: str | None = None  # failure category for incorrect / omission / hallucination
    quote_found: bool | None = None  # None when the prediction has no value or no quote
    quote_match: str | None = None  # "exact", or "loose" (letters and punctuation may differ)
    value_in_quote: bool | None = None
    location_match: bool | None = None  # None when gold has no position
    checks_ok: bool | None = None  # None when no check covers the field
    date_reading_ok: bool | None = None  # None unless the quote holds a two-way numeric date
    confidence: float | None = None
    tags: list[str] = field(default_factory=list)

    @property
    def is_correct(self) -> bool:
        return self.outcome in ("correct", "correct_absent")

    def accepted(self, policy: RoutingPolicy) -> bool:
        """Would this field be accepted without human review under ``policy``?"""
        return accepted(asdict(self), policy)

    def to_json(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class DocScore:
    rows: list[FieldRow]
    checks: list[CheckResult]
    doc_type_correct: bool


def _present(v: Any) -> bool:
    if isinstance(v, list):
        return any(_present(x) for x in v)
    return v is not None and not (isinstance(v, str) and not v.strip())


def score_document(
    pack: Pack, gold: GoldDoc, pred: Prediction, pages: list[PageText] | None
) -> DocScore:
    spec = pack.doc_type(gold.doc_type)
    checks = run_checks(spec, pred, pack.tolerances)
    status = field_check_status(checks)
    rows: list[FieldRow] = []
    for name, fspec in spec.fields.items():
        rows.append(
            _row(
                pack,
                gold,
                name,
                name,
                fspec,
                gold.fields.get(name, GoldField()),
                pred.fields.get(name),
                pages,
                status,
            )
        )
    if spec.line_items is not None:
        rows.extend(_line_rows(pack, gold, pred, pages, status))
    return DocScore(rows, checks, pred.doc_type in (None, gold.doc_type))


def _line_rows(
    pack: Pack,
    gold: GoldDoc,
    pred: Prediction,
    pages: list[PageText] | None,
    status: dict[str, bool],
) -> list[FieldRow]:
    li = pack.doc_type(gold.doc_type).line_items
    assert li is not None
    g_items = gold.line_items or []
    p_items = pred.line_items or []
    pairs = align_lines(g_items, p_items, li.key)
    rows = []
    for gi, pi in pairs:
        for sub, fspec in li.fields.items():
            g = g_items[gi][sub] if gi is not None else GoldField()
            p = p_items[pi].get(sub) if pi is not None else None
            idx = gi if gi is not None else f"extra{pi}"
            path = f"line_items[{idx}].{sub}"
            pred_path = f"line_items[{pi}].{sub}" if pi is not None else None
            rows.append(
                _row(
                    pack,
                    gold,
                    path,
                    f"line_items.{sub}",
                    fspec,
                    g,
                    p,
                    pages,
                    status,
                    status_key=pred_path,
                )
            )
    return rows


def align_lines(
    gold: list[dict], pred: list[dict], key: str
) -> list[tuple[int | None, int | None]]:
    """Greedy one-to-one alignment of predicted lines to gold lines by key similarity.

    Exact key matches pair first (in order), then the most similar remaining
    pairs (token overlap of at least 0.5, or near-identical
    characters ignoring spaces). Unpaired lines come back with
    ``None`` on the other side.
    """

    def key_of(item: dict) -> str:
        f = item.get(key)
        v = f.value if f is not None else None
        return norm_text(v) if v is not None else ""

    gk = [key_of(g) for g in gold]
    pk = [key_of(p) for p in pred]
    used_g: set[int] = set()
    used_p: set[int] = set()
    pairs: list[tuple[int | None, int | None]] = []
    for i, g in enumerate(gk):
        for j, p in enumerate(pk):
            if j not in used_p and g and g == p:
                pairs.append((i, j))
                used_g.add(i)
                used_p.add(j)
                break
    scored = []
    for i, g in enumerate(gk):
        if i in used_g:
            continue
        for j, p in enumerate(pk):
            if j in used_p:
                continue
            sim = _similarity(g, p)
            if sim >= 0.5:
                scored.append((-sim, i, j))
    for _, i, j in sorted(scored):
        if i not in used_g and j not in used_p:
            pairs.append((i, j))
            used_g.add(i)
            used_p.add(j)
    pairs += [(i, None) for i in range(len(gold)) if i not in used_g]
    pairs += [(None, j) for j in range(len(pred)) if j not in used_p]
    return sorted(pairs, key=lambda t: (t[0] is None, t[0] if t[0] is not None else t[1]))


def _similarity(a: str, b: str) -> float:
    """The larger of token overlap and character similarity (spaces removed)."""
    ta, tb = set(a.split()), set(b.split())
    tokens = len(ta & tb) / len(ta | tb) if ta | tb else 0.0
    chars = SequenceMatcher(None, a.replace(" ", ""), b.replace(" ", "")).ratio()
    return max(tokens, chars if chars >= 0.8 else 0.0)


def _row(
    pack: Pack,
    gold: GoldDoc,
    path: str,
    group: str,
    fspec: FieldSpec,
    g: GoldField,
    p: PredField | None,
    pages: list[PageText] | None,
    status: dict[str, bool],
    status_key: str | None = None,
) -> FieldRow:
    pred_value = p.value if p is not None and _present(p.value) else None
    gold_value = g.value if _present(g.value) else None
    error = None
    if gold_value is None and pred_value is None:
        outcome = "correct_absent"
    elif gold_value is None:
        outcome, error = "hallucination", "hallucination"
    elif pred_value is None:
        outcome, error = "omission", "omission"
    else:
        try:
            ok = compare.same_value(fspec, gold_value, pred_value, pack.tolerances)
            outcome = "correct" if ok else "incorrect"
        except compare.Unparseable:
            outcome, error = "incorrect", "format_error"
        if outcome == "incorrect" and error is None:
            error = classify_error(pack, gold, fspec, gold_value, pred_value)
    row = FieldRow(
        doc_id=gold.doc_id,
        doc_type=gold.doc_type,
        field=path,
        field_group=group,
        field_type=fspec.type,
        required=fspec.required,
        gold=gold_value,
        pred=pred_value,
        outcome=outcome,
        error=error,
        confidence=p.confidence if p is not None else None,
        checks_ok=status.get(status_key or path),
        tags=list(gold.tags),
    )
    if pred_value is not None and p is not None and p.evidence is not None and pages:
        _check_evidence(row, pack, fspec, p.evidence, g.evidence, pages)
    elif pred_value is not None:
        row.quote_found = False
        row.value_in_quote = False
    return row


def _check_evidence(
    row: FieldRow,
    pack: Pack,
    fspec: FieldSpec,
    ev: Evidence,
    gold_ev: list[Evidence],
    pages: list[PageText],
) -> None:
    if not 1 <= ev.page <= len(pages) or not ev.quote.strip():
        row.quote_found = row.value_in_quote = False
        return
    page = pages[ev.page - 1]
    spans = find_quote(page, ev.quote)
    row.quote_match = "exact" if spans else None
    if not spans and (spans := find_quote_loose(page, ev.quote)):
        row.quote_match = "loose"
    row.quote_found = bool(spans)
    row.value_in_quote = row.quote_found and compare.value_in_text(
        fspec, row.pred, ev.quote, pack.tolerances
    )
    if fspec.type == "date" and row.quote_found:
        try:
            value = compare.canonical(fspec, row.pred)
        except compare.Unparseable:
            value = None
        if value is not None:
            order = n.numeric_date_order("\n".join(pg.text for pg in pages))
            row.date_reading_ok = n.date_reading_ok(value, ev.quote, order)
    targets = [g.bbox for g in gold_ev if g.page == ev.page and g.bbox is not None]
    if not any(g.bbox is not None for g in gold_ev):
        return  # gold has no positions (or no value): location is not scored
    if not spans or not targets:
        row.location_match = False
        return
    row.location_match = any(
        (box := page.span_box(s, e)) is not None and overlap_ratio(box, t) >= LOCATION_MIN_OVERLAP
        for s, e in spans
        for t in targets
    )


def classify_error(
    pack: Pack, gold: GoldDoc, fspec: FieldSpec, gold_value: Any, pred_value: Any
) -> str:
    """Name the kind of wrong value: a value from another field, a day/month swap, or other."""
    if fspec.type == "date":
        try:
            g = compare.canonical(fspec, gold_value)
            p = compare.canonical(fspec, pred_value)
            if g.day <= 12 and (p.year, p.month, p.day) == (g.year, g.day, g.month):
                return "day_month_swap"
        except (compare.Unparseable, ValueError):
            pass
    spec = pack.doc_type(gold.doc_type)
    for other, ospec in spec.fields.items():
        og = gold.fields.get(other)
        if og is None or not _present(og.value) or ospec.type != fspec.type:
            continue
        try:
            if compare.same_value(ospec, og.value, pred_value, pack.tolerances):
                return "field_confusion"
        except compare.Unparseable:
            continue
    return "wrong_value"
