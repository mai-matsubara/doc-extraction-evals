"""Extractors: things that turn a document into a :class:`Prediction`.

All of these run without a model API:

- ``oracle``: returns the gold labels. A sanity check for the scorer (must score 100%).
- ``perturbed``: the oracle plus seeded, labelled mistakes of known kinds. Used to test
  the scorer, routing and gate. Its numbers describe the harness, never a model.
- ``replay``: reads predictions recorded earlier (JSONL). This is how model runs are
  re-scored and how tests cover model-shaped output without an API key.
- ``rules``: label-and-regex extraction over the PDF text layer. A real, free baseline
  that any model-based extractor has to beat.

Model-backed extractors will implement the same ``extract`` signature.
"""

from __future__ import annotations

import json
import random
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from doc_extraction_evals.docset import Evidence, GoldDoc, ManifestEntry, PredField, Prediction
from doc_extraction_evals.doctext import PageText
from doc_extraction_evals.normalize import date_candidates, parse_currency, parse_date
from doc_extraction_evals.pack import Pack


@dataclass
class DocInput:
    entry: ManifestEntry
    path: Path
    pages: list[PageText]
    gold: GoldDoc | None = None  # only the oracle-style extractors may read this


@dataclass
class Extraction:
    prediction: Prediction
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    latency_ms: float | None = None  # None: use the measured wall time
    error: str | None = None
    meta: dict[str, Any] = field(default_factory=dict)


class Extractor(Protocol):
    name: str
    config: dict[str, Any]

    def extract(self, doc: DocInput) -> Extraction: ...


# --------------------------------------------------------------------------- oracle family


def gold_to_prediction(gold: GoldDoc) -> Prediction:
    def pf(g) -> PredField:
        ev = g.evidence[0] if g.evidence else None
        value = g.value[0] if isinstance(g.value, list) and g.value else g.value
        return PredField(
            value=value,
            confidence=1.0,
            evidence=Evidence(page=ev.page, quote=ev.quote) if ev else None,
        )

    return Prediction(
        doc_type=gold.doc_type,
        fields={k: pf(v) for k, v in gold.fields.items()},
        line_items=[{k: pf(v) for k, v in item.items()} for item in gold.line_items or []]
        if gold.line_items is not None
        else None,
    )


class OracleExtractor:
    name = "oracle"

    def __init__(self) -> None:
        self.config: dict[str, Any] = {}

    def extract(self, doc: DocInput) -> Extraction:
        assert doc.gold is not None, "oracle needs gold"
        return Extraction(gold_to_prediction(doc.gold))


MISTAKES = ("drop", "invent", "swap_total_subtotal", "day_month_swap", "bad_quote", "drop_line")


class PerturbedOracle:
    """Gold with seeded mistakes. ``rate`` is the chance each mistake kind hits a document."""

    name = "perturbed"

    def __init__(self, seed: int = 0, rate: float = 0.15) -> None:
        self.seed, self.rate = seed, rate
        self.config = {"seed": seed, "rate": rate}

    def extract(self, doc: DocInput) -> Extraction:
        assert doc.gold is not None, "perturbed oracle needs gold"
        rng = random.Random(f"{self.seed}-{doc.entry.doc_id}")
        pred = gold_to_prediction(doc.gold)
        applied = []
        fields = pred.fields
        present = sorted(k for k, f in fields.items() if f.value is not None)
        absent = sorted(k for k, f in fields.items() if f.value is None)
        if rng.random() < self.rate and present:
            k = rng.choice(present)
            fields[k] = PredField(value=None)
            applied.append(f"drop:{k}")
        if rng.random() < self.rate and absent:
            k = rng.choice(absent)
            fake = (
                "2026-12-31"
                if "date" in k
                else "0.00"
                if k in ("tax", "discount", "shipping", "subtotal")
                else "N/A"
            )
            fields[k] = PredField(value=fake, confidence=0.6)
            applied.append(f"invent:{k}")
        if (
            rng.random() < self.rate
            and fields.get("subtotal")
            and fields.get("total")
            and (fields["subtotal"].value is not None)
        ):
            fields["total"] = fields["subtotal"].model_copy()
            applied.append("swap_total_subtotal")
        for k, f in fields.items():
            if "date" in k and f.value and rng.random() < self.rate:
                d = parse_date(f.value)
                if d and d.day <= 12 and d.day != d.month:
                    f.value = d.replace(month=d.day, day=d.month).isoformat()
                    applied.append(f"day_month_swap:{k}")
        if rng.random() < self.rate and present:
            k = rng.choice(present)
            if fields[k].evidence is not None and fields[k].value is not None:
                fields[k].evidence = Evidence(page=fields[k].evidence.page, quote="see above")
                applied.append(f"bad_quote:{k}")
        if rng.random() < self.rate and pred.line_items:
            pred.line_items.pop(rng.randrange(len(pred.line_items)))
            applied.append("drop_line")
        return Extraction(pred, meta={"mistakes": applied})


def replay_record(doc_id: str, extractor: Any, result: Extraction) -> dict[str, Any]:
    """One line of the replay format that :class:`ReplayExtractor` reads."""
    return {
        "doc_id": doc_id,
        "extractor": extractor.name,
        "config": extractor.config,
        "prediction": result.prediction.model_dump(mode="json"),
        "input_tokens": result.input_tokens,
        "output_tokens": result.output_tokens,
        "cost_usd": result.cost_usd,
        "latency_ms": result.latency_ms,
        "error": result.error,
        "meta": result.meta,
    }


class ReplayExtractor:
    """Predictions recorded earlier: JSONL lines ``{"doc_id", "prediction", ...usage}``."""

    name = "replay"

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.records: dict[str, dict[str, Any]] = {}
        for line in self.path.read_text().splitlines():
            if line.strip():
                rec = json.loads(line)
                self.records[rec["doc_id"]] = rec
        first = next(iter(self.records.values()), {})
        self.config = {"source": self.path.name, **first.get("config", {})}
        self.name = f"replay:{first.get('extractor', 'unknown')}"

    def extract(self, doc: DocInput) -> Extraction:
        rec = self.records.get(doc.entry.doc_id)
        if rec is None:
            return Extraction(Prediction(), error="no recorded prediction")
        return Extraction(
            Prediction.model_validate(rec.get("prediction") or {}),
            input_tokens=rec.get("input_tokens", 0),
            output_tokens=rec.get("output_tokens", 0),
            cost_usd=rec.get("cost_usd", 0.0),
            latency_ms=rec.get("latency_ms"),
            error=rec.get("error"),
            meta=rec.get("meta") or {},
        )


# --------------------------------------------------------------------------- rules baseline

_LABELS: dict[str, list[str]] = {
    "invoice_number": [r"invoice\s*(?:no\.?|#|number)"],
    "invoice_date": [r"invoice\s*date", r"issued", r"date\s*of\s*issue"],
    "due_date": [r"due\s*date", r"payment\s*due"],
    "subtotal": [r"subtotal", r"net\s*amount", r"sub-total"],
    "discount": [r"discount"],
    "shipping": [r"shipping", r"delivery"],
    "tax": [r"tax\b.*?", r"vat\b.*?", r"sales\s*tax.*?"],
    "total": [r"total", r"amount\s*due", r"total\s*due"],
}
_AMOUNT = r"(?P<v>-?[$€£]?\s?-?\d[\d.,]*\d(?:\s?[€$£])?)"


class RuleExtractor:
    """Same-line "Label value" patterns over the text layer. Deliberately simple."""

    name = "rules"

    def __init__(self) -> None:
        self.config = {"version": 1}

    def extract(self, doc: DocInput) -> Extraction:
        lines = [
            (i + 1, ln.strip())
            for i, p in enumerate(doc.pages)
            for ln in p.text.splitlines()
            if ln.strip()
        ]
        fields: dict[str, PredField] = {}
        is_receipt = doc.entry.doc_type == "receipt"
        dollar = any("$" in ln for _, ln in lines)

        def put(name: str, value: Any, page: int, quote: str) -> None:
            if name not in fields and value not in (None, ""):
                fields[name] = PredField(
                    value=value, evidence=Evidence(page=page, quote=quote), confidence=0.5
                )

        if lines:
            page, first = lines[0]
            put(
                "merchant_name" if is_receipt else "vendor_name",
                re.sub(r"\s*\bINVOICE\b\s*$", "", first).strip().title()
                if is_receipt
                else re.sub(r"\s*\bINVOICE\b\s*$", "", first).strip(),
                page,
                first,
            )
        for idx, (page, ln) in enumerate(lines):
            low = ln.lower()
            for name, pats in _LABELS.items():
                for pat in pats:
                    if name in ("subtotal", "discount", "shipping", "tax", "total"):
                        m = re.match(rf"^{pat}\s+{_AMOUNT}$", ln, re.IGNORECASE)
                        if m and not (name == "total" and low.startswith("subtotal")):
                            put(name, m["v"], page, ln)
                    elif name == "invoice_number":
                        m = re.search(rf"{pat}\s*[:#]?\s*(?P<v>[A-Z0-9][\w/-]+)", ln, re.IGNORECASE)
                        if m:
                            put(name, m["v"], page, ln)
                    else:
                        m = re.search(rf"{pat}\s*:?\s*(?P<v>.+)$", ln, re.IGNORECASE)
                        if m:
                            put(name, _date_value(m["v"], dollar), page, ln)
            if re.match(r"^(bill\s*to|billed\s*to)$", low) and idx + 1 < len(lines):
                put("customer_name", lines[idx + 1][1], lines[idx + 1][0], lines[idx + 1][1])
            m = re.match(r"^currency:?\s*([A-Z]{3})$", ln, re.IGNORECASE)
            if m:
                put("currency", m[1].upper(), page, ln)
            m = re.match(r"^date\s+(?P<v>.+?)(?:\s+\d{1,2}:\d{2})?$", ln, re.IGNORECASE)
            if m and is_receipt:
                put("transaction_date", _date_value(m["v"], dollar), page, ln)
            m = re.match(r"^paid\s*by\s+(cash|card|mobile)", ln, re.IGNORECASE)
            if m:
                put("payment_method", m[1].lower(), page, ln)
        if "currency" not in fields and "total" in fields:
            ev = fields["total"].evidence
            cur = parse_currency(str(fields["total"].value))
            if cur and ev:
                put("currency", cur, ev.page, ev.quote)
        items = []
        item_re = (
            re.compile(r"^(?P<q>\d+)\s*x\s+(?P<d>.+?)\s+(?P<a>\d[\d.,]*\d)$")
            if is_receipt
            else re.compile(
                r"^(?P<d>.+?)\s+(?P<q>\d+)\s+(?P<u>\d[\d.,]*\d)\s+"
                r"(?P<a>\d[\d.,]*\d)$"
            )
        )
        for page, ln in lines:
            m = item_re.match(ln)
            if not m:
                continue
            item = {
                "description": PredField(value=m["d"], evidence=Evidence(page=page, quote=ln)),
                "quantity": PredField(value=m["q"], evidence=Evidence(page=page, quote=ln)),
                "amount": PredField(value=m["a"], evidence=Evidence(page=page, quote=ln)),
            }
            if not is_receipt:
                item["unit_price"] = PredField(value=m["u"], evidence=Evidence(page=page, quote=ln))
            items.append(item)
        return Extraction(Prediction(doc_type=doc.entry.doc_type, fields=fields, line_items=items))


def _date_value(text: str, month_first: bool) -> str | None:
    d = parse_date(text.strip())
    if d:
        return d.isoformat()
    cands = sorted(date_candidates(text))
    if not cands:
        return None
    if len(cands) == 1:
        return cands[0].isoformat()
    m = re.search(r"\b(\d{1,2})[/.](\d{1,2})[/.](\d{4})\b", text)
    if not m:
        return cands[0].isoformat()
    a, b, y = int(m[1]), int(m[2]), int(m[3])
    month, day = (a, b) if month_first else (b, a)
    return f"{y:04d}-{month:02d}-{day:02d}"


def make_extractor(spec: str, pack: Pack | None = None) -> Extractor:
    """Build an extractor from a CLI string.

    ``oracle``, ``rules``, ``perturbed[:seed[:rate]]``, ``replay:<path>``, or
    ``claude:<model>[:<input_mode>[:<schema_style>[:<effort>]]]`` (calls the API), or
    ``cascade:<stage>><stage>...`` with any of these as stages (ADR-0012).
    """
    kind, _, rest = spec.partition(":")
    if kind == "cascade":
        from doc_extraction_evals.cascade import CascadeExtractor

        if pack is None:
            raise SystemExit("the cascade extractor needs a pack")
        specs = [x.strip() for x in rest.split(">") if x.strip()]
        return CascadeExtractor(pack, [make_extractor(x, pack) for x in specs], specs)
    if kind == "oracle":
        return OracleExtractor()
    if kind == "rules":
        return RuleExtractor()
    if kind == "perturbed":
        parts = rest.split(":") if rest else []
        return PerturbedOracle(
            int(parts[0]) if parts else 0, float(parts[1]) if len(parts) > 1 else 0.15
        )
    if kind == "replay":
        return ReplayExtractor(rest)
    if kind == "claude":
        from doc_extraction_evals.claude import ClaudeExtractor

        if pack is None:
            raise SystemExit("the claude extractor needs a pack")
        parts = [p for p in rest.split(":") if p]
        keys = ["model", "input_mode", "schema_style", "effort"]
        return ClaudeExtractor(pack, **dict(zip(keys, parts, strict=False)))
    raise SystemExit(f"unknown extractor {spec!r}")
