"""OpenTelemetry setup (ADR-0006).

Exporter is chosen by ``DEX_TRACE_EXPORTER``:

- ``none`` (default): spans are created (so trace ids exist) but not exported
- ``console``: print spans to stderr
- ``otlp``: OTLP/HTTP. Endpoint and headers come from the standard
  ``OTEL_EXPORTER_OTLP_ENDPOINT`` / ``OTEL_EXPORTER_OTLP_HEADERS`` variables, so
  the same code points at a local Jaeger (``http://localhost:4318``) or Langfuse.

``OTEL_SERVICE_NAME`` defaults to ``doc-extraction-evals``.
"""

from __future__ import annotations

import os
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import (
    BatchSpanProcessor,
    ConsoleSpanExporter,
    SimpleSpanProcessor,
    SpanExporter,
)
from opentelemetry.trace import Span, Status, StatusCode

TRACER_NAME = "doc_extraction_evals"
_configured: TracerProvider | None = None


def setup_tracing(exporter: str | None = None) -> TracerProvider:
    """Register a global tracer provider once; later calls return the same one."""
    global _configured
    if _configured is not None:
        return _configured
    kind = (exporter or os.environ.get("DEX_TRACE_EXPORTER", "none")).lower()
    service = os.environ.get("OTEL_SERVICE_NAME", "doc-extraction-evals")
    provider = TracerProvider(resource=Resource.create({"service.name": service}))
    if kind == "console":
        provider.add_span_processor(SimpleSpanProcessor(ConsoleSpanExporter(out=sys.stderr)))
    elif kind == "otlp":
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter

        provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter()))
    elif kind != "none":
        raise ValueError(f"DEX_TRACE_EXPORTER must be none, console or otlp; got {kind!r}")
    trace.set_tracer_provider(provider)
    _configured = provider
    return provider


def use_exporter(exporter: SpanExporter) -> TracerProvider:
    """Register a provider that sends spans to ``exporter`` (tests)."""
    global _configured
    provider = TracerProvider(resource=Resource.create({"service.name": "dex-test"}))
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    trace.set_tracer_provider(provider)
    _configured = provider
    return provider


def tracer() -> trace.Tracer:
    return trace.get_tracer(TRACER_NAME)


def trace_id_hex(span: Span) -> str | None:
    ctx = span.get_span_context()
    return format(ctx.trace_id, "032x") if ctx.is_valid else None


@contextmanager
def stage(name: str, **attributes: Any) -> Iterator[Span]:
    """A child span for one pipeline stage; marks ERROR if the block raises."""
    with tracer().start_as_current_span(name, record_exception=True) as span:
        for k, v in attributes.items():
            if v is not None:
                span.set_attribute(k, v)
        try:
            yield span
        except Exception as e:
            span.set_status(Status(StatusCode.ERROR, f"{type(e).__name__}: {e}"))
            raise


def flush() -> None:
    if _configured is not None:
        _configured.force_flush()
