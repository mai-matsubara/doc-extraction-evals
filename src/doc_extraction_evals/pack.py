"""Task packs: the declarative description of one extraction task (ADR-0001).

A pack folder holds ``pack.yaml``. It names the document types, the fields of
each type (type, description, required or not), optional line items, the
consistency checks between fields, the source of documents and the review
routing policy. Everything else in the package reads a :class:`Pack`; nothing
else knows about invoices.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

FieldType = Literal[
    "name", "id", "text", "clause", "date", "money", "number", "currency", "enum", "bool"
]

PACKS_DIR = Path(__file__).resolve().parents[2] / "packs"


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class FieldSpec(_Strict):
    type: FieldType
    description: str
    required: bool = True
    values: list[str] | None = None  # enum only

    @model_validator(mode="after")
    def _enum_values(self) -> FieldSpec:
        if (self.type == "enum") != (self.values is not None):
            raise ValueError("'values' is required for enum fields and only for them")
        return self


class LineItemSpec(_Strict):
    description: str
    key: str
    fields: dict[str, FieldSpec]

    @model_validator(mode="after")
    def _key_exists(self) -> LineItemSpec:
        if self.key not in self.fields:
            raise ValueError(f"line item key {self.key!r} is not a line item field")
        return self


class CheckSpec(_Strict):
    """One consistency rule between extracted values (see ``checks.py``)."""

    kind: Literal["product", "sum", "linear"]
    equals: str
    scope: Literal["line_items"] | None = None
    factors: list[str] | None = None
    items: str | None = None
    terms: dict[str, float] | None = None

    @model_validator(mode="after")
    def _shape(self) -> CheckSpec:
        need = {"product": ("factors", "scope"), "sum": ("items",), "linear": ("terms",)}
        for attr in need[self.kind]:
            if getattr(self, attr) is None:
                raise ValueError(f"{self.kind} check needs {attr!r}")
        return self

    @property
    def name(self) -> str:
        if self.kind == "product":
            return f"{self.scope}: {' x '.join(self.factors or [])} = {self.equals}"
        if self.kind == "sum":
            return f"sum({self.items}) = {self.equals}"
        terms = " ".join(
            f"{'+' if w > 0 else '-'} {f}" for f, w in (self.terms or {}).items()
        ).lstrip("+ ")
        return f"{terms} = {self.equals}"


class DocTypeSpec(_Strict):
    description: str
    fields: dict[str, FieldSpec]
    line_items: LineItemSpec | None = None
    checks: list[CheckSpec] = Field(default_factory=list)

    @model_validator(mode="after")
    def _checks_reference_fields(self) -> DocTypeSpec:
        line = set(self.line_items.fields) if self.line_items else set()
        for check in self.checks:
            if check.kind == "product":
                missing = {*(check.factors or []), check.equals} - line
            elif check.kind == "sum":
                prefix, _, sub = (check.items or "").partition(".")
                missing = ({sub} - line if prefix == "line_items" else {check.items}) | (
                    {check.equals} - set(self.fields)
                )
            else:
                missing = {*(check.terms or {}), check.equals} - set(self.fields)
            missing.discard(None)
            if missing:
                raise ValueError(f"check {check.name!r} references unknown fields {missing}")
        return self


class Tolerances(_Strict):
    money_abs: float = 0.01
    number_rel: float = 0.001
    clause_f1: float = 0.5  # token F1 a ``clause`` prediction needs against a gold span


class RoutingPolicy(_Strict):
    require_grounded_quote: bool = True
    require_value_in_quote: bool = True
    require_checks_pass: bool = True
    # A numeric date such as 05/01/2026 reads two ways; accept it only when the
    # document shows which order it uses and the value follows that order.
    require_settled_dates: bool = True
    # Accept a quote matched loosely (same digits; letters and punctuation may
    # differ, as OCR text often does). Off: only exact quotes count as found.
    accept_loose_quotes: bool = True
    accept_null_for_optional: bool = False


class SplitSpec(_Strict):
    seed: int
    count: int


class SourceSpec(_Strict):
    kind: Literal["synthetic", "public"]
    generator: str | None = None
    adapter: str | None = None  # public data: the importer that converts it (dex-import)
    url: str | None = None
    license: str | None = None
    citation: str | None = None
    splits: dict[str, SplitSpec] = Field(default_factory=dict)


class Pack(_Strict):
    name: str
    version: int
    description: str
    source: SourceSpec
    tolerances: Tolerances = Field(default_factory=Tolerances)
    doc_types: dict[str, DocTypeSpec]
    routing: RoutingPolicy = Field(default_factory=RoutingPolicy)

    def doc_type(self, name: str) -> DocTypeSpec:
        try:
            return self.doc_types[name]
        except KeyError:
            raise KeyError(f"pack {self.name!r} has no doc type {name!r}") from None

    @property
    def tag(self) -> str:
        return f"{self.name}@v{self.version}"


def load_pack(name_or_path: str | Path) -> Pack:
    """Load a pack by folder name under ``packs/`` or by a path to its folder or yaml."""
    path = Path(name_or_path)
    if not path.exists():
        path = PACKS_DIR / str(name_or_path)
    if path.is_dir():
        path = path / "pack.yaml"
    if not path.exists():
        raise FileNotFoundError(f"no pack at {name_or_path!r}")
    return Pack.model_validate(yaml.safe_load(path.read_text()))
