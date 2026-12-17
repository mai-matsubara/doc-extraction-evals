from __future__ import annotations

from pathlib import Path

import pytest
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from doc_extraction_evals import telemetry
from doc_extraction_evals.docset import DocSet
from doc_extraction_evals.pack import Pack, load_pack
from doc_extraction_evals.synth.cli import generate_split

ROOT = Path(__file__).resolve().parents[1]

# The global tracer provider can be set only once per process, so tests share one
# in-memory exporter (the same approach as setting it at start-up in production).
SPANS = InMemorySpanExporter()
telemetry.use_exporter(SPANS)


@pytest.fixture(scope="session")
def pack() -> Pack:
    return load_pack("invoices")


@pytest.fixture(scope="session")
def dev_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The full dev split, generated once per test session."""
    return generate_split("invoices", "dev", tmp_path_factory.mktemp("dev"))


@pytest.fixture(scope="session")
def dev(dev_dir: Path) -> DocSet:
    return DocSet(dev_dir)
