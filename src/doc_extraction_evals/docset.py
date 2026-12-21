"""Document sets: documents on disk plus their gold labels (ADR-0001).

A document set is a folder::

    manifest.jsonl          one line per document: doc_id, doc_type, file, pages, source, tags
    docs/<doc_id>.pdf       the document
    gold/<doc_id>.json      the gold labels (:class:`GoldDoc`)

The synthetic generator writes this layout, and adapters for public datasets will
convert to it, so the runner and scorer never care where documents came from.
A held-out set can live outside the repository in the same layout.

Predictions use a separate, smaller shape (:class:`Prediction`): one value per
field, at most one evidence quote, and an optional self-reported confidence.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class Evidence(BaseModel):
    """Where a value is printed. ``page`` is 1-based; ``bbox`` is PDF points
    (x0, y0, x1, y1, origin bottom-left), known for gold labels only."""

    model_config = ConfigDict(extra="forbid")
    page: int = Field(ge=1)
    quote: str
    bbox: tuple[float, float, float, float] | None = None


class GoldField(BaseModel):
    model_config = ConfigDict(extra="forbid")
    value: Any = None
    evidence: list[Evidence] = Field(default_factory=list)


class GoldDoc(BaseModel):
    model_config = ConfigDict(extra="forbid")
    doc_id: str
    doc_type: str
    pack: str
    fields: dict[str, GoldField]
    line_items: list[dict[str, GoldField]] | None = None
    tags: list[str] = Field(default_factory=list)


class PredField(BaseModel):
    model_config = ConfigDict(extra="ignore")
    value: Any = None
    evidence: Evidence | None = None
    confidence: float | None = None


class Prediction(BaseModel):
    """What an extractor returns for one document."""

    model_config = ConfigDict(extra="ignore")
    doc_type: str | None = None
    fields: dict[str, PredField] = Field(default_factory=dict)
    line_items: list[dict[str, PredField]] | None = None


class ManifestEntry(BaseModel):
    model_config = ConfigDict(extra="forbid")
    doc_id: str
    doc_type: str
    file: str
    pages: int
    source: str
    tags: list[str] = Field(default_factory=list)


class DocSet:
    def __init__(self, root: str | Path):
        self.root = Path(root)
        manifest = self.root / "manifest.jsonl"
        if not manifest.exists():
            raise FileNotFoundError(f"{manifest} not found; generate or download the set first")
        self.entries = [
            ManifestEntry.model_validate_json(line)
            for line in manifest.read_text().splitlines()
            if line.strip()
        ]

    def __len__(self) -> int:
        return len(self.entries)

    def __iter__(self) -> Iterator[ManifestEntry]:
        return iter(self.entries)

    def path(self, entry: ManifestEntry) -> Path:
        return self.root / entry.file

    def gold(self, entry: ManifestEntry) -> GoldDoc:
        return GoldDoc.model_validate_json(
            (self.root / "gold" / f"{entry.doc_id}.json").read_text()
        )


def write_docset(root: str | Path, items: list[tuple[ManifestEntry, bytes, GoldDoc]]) -> Path:
    """Write documents, gold labels and the manifest. Overwrites files it writes.

    Stops before writing anything if two documents share an id: the second would
    overwrite the first one's files and the manifest would list the id twice.
    """
    counts = Counter(entry.doc_id for entry, _, _ in items)
    dupes = sorted(d for d, n in counts.items() if n > 1)
    if dupes:
        raise ValueError(f"{len(dupes)} duplicate doc_id(s), e.g. {dupes[:3]}")
    root = Path(root)
    (root / "docs").mkdir(parents=True, exist_ok=True)
    (root / "gold").mkdir(parents=True, exist_ok=True)
    lines = []
    for entry, data, gold in items:
        (root / entry.file).write_bytes(data)
        (root / "gold" / f"{entry.doc_id}.json").write_text(
            json.dumps(gold.model_dump(mode="json"), indent=1, ensure_ascii=False) + "\n"
        )
        lines.append(entry.model_dump_json())
    (root / "manifest.jsonl").write_text("\n".join(lines) + "\n")
    return root


def fingerprint(root: str | Path) -> dict[str, dict[str, str]]:
    """sha256 of every document and gold file in a set, to detect unintended changes."""
    ds = DocSet(root)
    out = {}
    for e in ds:
        out[e.doc_id] = {
            "pdf": hashlib.sha256(ds.path(e).read_bytes()).hexdigest(),
            "gold": hashlib.sha256(
                (ds.root / "gold" / f"{e.doc_id}.json").read_bytes()
            ).hexdigest(),
        }
    return out
