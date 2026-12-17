"""Model-based extractor using the Claude API (ADR-0011).

One request per document. The request carries:

- a system prompt built from the pack (``prompting.instructions``), marked for
  prompt caching because it is the same for every document of a type;
- the document as page text, page images, both, or the PDF itself
  (``input_mode``);
- an output schema built from the pack (``prompting.output_schema``) through
  structured outputs, so the reply is JSON in the prediction shape.

The reply is parsed into a :class:`Prediction` and scored like any other
extractor. Refusals, truncated replies and unparseable output are recorded as
document errors, never as wrong values.

Costs come from the token counts the API returns and the price table below.
``estimate`` gives the expected cost before a run, and ``guard`` refuses runs
whose estimate exceeds a limit. The Message Batches API (half price, results
within a day) is supported through ``batch_requests`` and ``collect_batch``.

Tests use a recorded client; nothing here is called without credentials.
"""

from __future__ import annotations

import base64
import io
import json
import time
from dataclasses import dataclass
from typing import Any, Literal

import pypdfium2 as pdfium

from doc_extraction_evals.extractors import DocInput, Extraction
from doc_extraction_evals.pack import Pack
from doc_extraction_evals.prompting import (
    PROMPT_VERSION,
    SchemaStyle,
    instructions,
    output_schema,
    to_prediction,
)

InputMode = Literal["text", "images", "text+images", "pdf"]
INPUT_MODES: tuple[str, ...] = ("text", "images", "text+images", "pdf")

# USD per million tokens (cached 2026-11). Haiku 5.5 prices are for prompts up
# to 100K tokens; longer prompts cost more (LONG_PROMPT below).
PRICES_PER_MTOK = {
    "claude-haiku-5-5": {"input": 0.10, "output": 0.50, "cache_read": 0.01, "cache_write": 0.125},
    "claude-sonnet-5-5": {"input": 2.00, "output": 10.00, "cache_read": 0.10, "cache_write": 2.50},
    "claude-opus-5-5": {"input": 4.00, "output": 20.00, "cache_read": 0.20, "cache_write": 5.00},
}
LONG_PROMPT = {"claude-haiku-5-5": (100_000, {"input": 0.50, "output": 2.50})}
BATCH_DISCOUNT = 0.5
MODEL_ALIASES = {
    "haiku": "claude-haiku-5-5",
    "sonnet": "claude-sonnet-5-5",
    "opus": "claude-opus-5-5",
}

REQUEST_TIMEOUT_S = 300
IMAGE_SCALE = 1.5  # 108 dpi: a Letter page is 918 x 1188 px, under the API's resize limit


@dataclass
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_input_tokens: int = 0
    cache_creation_input_tokens: int = 0

    @classmethod
    def from_api(cls, u: Any) -> Usage:
        return cls(
            input_tokens=getattr(u, "input_tokens", 0) or 0,
            output_tokens=getattr(u, "output_tokens", 0) or 0,
            cache_read_input_tokens=getattr(u, "cache_read_input_tokens", 0) or 0,
            cache_creation_input_tokens=getattr(u, "cache_creation_input_tokens", 0) or 0,
        )

    @property
    def prompt_tokens(self) -> int:
        return self.input_tokens + self.cache_read_input_tokens + self.cache_creation_input_tokens


def cost_usd(model: str, usage: Usage, *, batch: bool = False) -> float:
    p = dict(PRICES_PER_MTOK[model])
    if model in LONG_PROMPT and usage.prompt_tokens > LONG_PROMPT[model][0]:
        p.update(LONG_PROMPT[model][1])
    total = (
        usage.input_tokens * p["input"]
        + usage.output_tokens * p["output"]
        + usage.cache_read_input_tokens * p["cache_read"]
        + usage.cache_creation_input_tokens * p["cache_write"]
    ) / 1_000_000
    return total * (BATCH_DISCOUNT if batch else 1.0)


def page_text_block(doc: DocInput) -> dict[str, Any]:
    pages = "\n".join(
        f'<page number="{i}">\n{p.text.strip()}\n</page>' for i, p in enumerate(doc.pages, start=1)
    )
    return {"type": "text", "text": f"<document>\n{pages}\n</document>"}


def page_image_blocks(doc: DocInput, scale: float = IMAGE_SCALE) -> list[dict[str, Any]]:
    blocks: list[dict[str, Any]] = []
    pdf = pdfium.PdfDocument(doc.path)
    try:
        for i, page in enumerate(pdf, start=1):
            buf = io.BytesIO()
            page.render(scale=scale, grayscale=True).to_pil().save(buf, "PNG", optimize=True)
            blocks.append({"type": "text", "text": f"Page {i}:"})
            blocks.append(
                {
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": "image/png",
                        "data": base64.standard_b64encode(buf.getvalue()).decode("ascii"),
                    },
                }
            )
    finally:
        pdf.close()
    return blocks


def pdf_block(doc: DocInput) -> dict[str, Any]:
    return {
        "type": "document",
        "source": {
            "type": "base64",
            "media_type": "application/pdf",
            "data": base64.standard_b64encode(doc.path.read_bytes()).decode("ascii"),
        },
    }


# Output grows by about 250 tokens per line item (each field carries its quote),
# so 8,000 fit about 30 items and a long two-page invoice ran out. 16,000 fit
# about 60 and stay under the SDK's limit for requests without streaming
# (about 21,000). Only generated tokens are billed, so the cap costs nothing.
MAX_TOKENS = 16_000


class ClaudeExtractor:
    """Extract a document's fields with one Claude request."""

    def __init__(
        self,
        pack: Pack,
        model: str = "claude-haiku-5-5",
        *,
        input_mode: InputMode = "text",
        schema_style: SchemaStyle = "described",
        effort: str = "low",
        max_tokens: int = MAX_TOKENS,
        client: Any = None,
    ) -> None:
        model = MODEL_ALIASES.get(model, model)
        if model not in PRICES_PER_MTOK:
            raise ValueError(f"no price for model {model!r}; add it to PRICES_PER_MTOK")
        if input_mode not in INPUT_MODES:
            raise ValueError(f"input_mode must be one of {INPUT_MODES}")
        self.pack = pack
        self.model = model
        self.input_mode = input_mode
        self.schema_style = schema_style
        self.effort = effort
        self.max_tokens = max_tokens
        self._client = client
        self.name = f"claude:{model.removeprefix('claude-')}:{input_mode}:{schema_style}:{effort}"
        self.config = {
            "model": model,
            "input_mode": input_mode,
            "schema_style": schema_style,
            "effort": effort,
            "max_tokens": max_tokens,
            "prompt_version": PROMPT_VERSION,
        }

    @property
    def client(self) -> Any:
        if self._client is None:
            import anthropic

            self._client = anthropic.Anthropic(timeout=REQUEST_TIMEOUT_S, max_retries=4)
        return self._client

    # ------------------------------------------------------------------ request

    def content(self, doc: DocInput) -> list[dict[str, Any]]:
        blocks: list[dict[str, Any]] = []
        if self.input_mode == "pdf":
            blocks.append(pdf_block(doc))
        if self.input_mode in ("images", "text+images"):
            blocks += page_image_blocks(doc)
        if self.input_mode in ("text", "text+images"):
            blocks.append(page_text_block(doc))
        blocks.append(
            {
                "type": "text",
                "text": f"Extract the fields of this {doc.entry.doc_type}. "
                "Pages are numbered from 1.",
            }
        )
        return blocks

    def request(self, doc: DocInput) -> dict[str, Any]:
        """Keyword arguments for ``client.messages.create`` (also a batch request's params)."""
        doc_type = doc.entry.doc_type
        return {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "system": [
                {
                    "type": "text",
                    "text": instructions(self.pack, doc_type, self.schema_style),
                    "cache_control": {"type": "ephemeral"},
                }
            ],
            "messages": [{"role": "user", "content": self.content(doc)}],
            "output_config": {
                "effort": self.effort,
                "format": {
                    "type": "json_schema",
                    "schema": output_schema(self.pack.doc_type(doc_type), self.schema_style),
                },
            },
        }

    # ----------------------------------------------------------------- response

    def parse(self, doc: DocInput, message: Any, *, batch: bool = False) -> Extraction:
        from doc_extraction_evals.docset import Prediction

        usage = Usage.from_api(getattr(message, "usage", None))
        cost = cost_usd(self.model, usage, batch=batch)
        meta = {
            "stop_reason": getattr(message, "stop_reason", None),
            "cache_read_input_tokens": usage.cache_read_input_tokens,
            "cache_creation_input_tokens": usage.cache_creation_input_tokens,
            "request_id": getattr(message, "_request_id", None),
        }
        common = {
            "input_tokens": usage.prompt_tokens,
            "output_tokens": usage.output_tokens,
            "cost_usd": cost,
            "meta": meta,
        }
        stop = meta["stop_reason"]
        if stop == "refusal":
            details = getattr(message, "stop_details", None)
            category = getattr(details, "category", None)
            return Extraction(Prediction(), error=f"refusal: {category}", **common)
        if stop == "max_tokens":
            return Extraction(Prediction(), error="truncated: max_tokens reached", **common)
        text = next(
            (b.text for b in getattr(message, "content", []) if getattr(b, "type", "") == "text"),
            None,
        )
        if text is None:
            return Extraction(Prediction(), error="no text block in reply", **common)
        try:
            data = json.loads(text)
            prediction = Prediction.model_validate(
                {"doc_type": doc.entry.doc_type, **to_prediction(data)}
            )
        except ValueError as e:
            return Extraction(Prediction(), error=f"unparseable reply: {e}"[:300], **common)
        return Extraction(prediction, **common)

    def extract(self, doc: DocInput) -> Extraction:
        started = time.perf_counter()
        message = self.client.messages.create(**self.request(doc))
        result = self.parse(doc, message)
        result.latency_ms = round((time.perf_counter() - started) * 1000, 2)
        return result

    # ------------------------------------------------------------------ batches

    def batch_requests(self, docs: list[DocInput]) -> tuple[list[dict[str, Any]], dict[str, str]]:
        """Batch requests and the custom_id -> doc_id map (ids must be short and plain)."""
        requests, ids = [], {}
        for i, doc in enumerate(docs):
            custom_id = f"doc-{i:05d}"
            ids[custom_id] = doc.entry.doc_id
            requests.append({"custom_id": custom_id, "params": self.request(doc)})
        return requests, ids

    def collect_batch(
        self, results: Any, docs: list[DocInput], ids: dict[str, str]
    ) -> dict[str, Extraction]:
        """Extractions by doc_id from ``client.messages.batches.results(batch_id)``."""
        from doc_extraction_evals.docset import Prediction

        by_doc = {d.entry.doc_id: d for d in docs}
        out: dict[str, Extraction] = {}
        for r in results:
            doc_id = ids.get(r.custom_id)
            if doc_id is None:
                continue
            kind = r.result.type
            if kind == "succeeded":
                out[doc_id] = self.parse(by_doc[doc_id], r.result.message, batch=True)
            else:
                detail = getattr(getattr(r.result, "error", None), "type", None)
                out[doc_id] = Extraction(Prediction(), error=f"batch {kind}: {detail}")
        for doc_id in by_doc.keys() - out.keys():
            out[doc_id] = Extraction(Prediction(), error="batch: no result")
        return out


# ---------------------------------------------------------------------- estimates


@dataclass
class Estimate:
    documents: int
    input_tokens: int
    output_tokens: int
    cost_usd: float
    counted: bool  # True: input tokens from the count_tokens endpoint; False: a rough guess

    def line(self) -> str:
        how = "counted" if self.counted else "estimated from characters"
        return (
            f"{self.documents} documents, {self.input_tokens:,} input tokens ({how}), "
            f"~{self.output_tokens:,} output tokens: about ${self.cost_usd:.4f}"
        )


def estimate(
    extractor: ClaudeExtractor,
    docs: list[DocInput],
    *,
    output_tokens_per_doc: int = 2_000,
    count_tokens: bool = False,
    batch: bool = False,
) -> Estimate:
    """Expected cost of a run.

    With ``count_tokens`` the input side comes from the free token-counting
    endpoint (needs credentials). Without it, text mode is approximated from
    the character count; image and PDF modes need ``count_tokens``. Output
    tokens include thinking and are a stated assumption, not a count.
    """
    total_in, cost = 0, 0.0
    for doc in docs:
        req = extractor.request(doc)
        if count_tokens:
            # The output schema adds prompt tokens; counting without it undercounts
            # (about 2.6K per invoice). Cache reads are priced as uncached: an upper bound.
            resp = extractor.client.messages.count_tokens(
                model=req["model"],
                system=req["system"],
                messages=req["messages"],
                output_config={"format": req["output_config"]["format"]},
            )
            tokens = resp.input_tokens
        elif extractor.input_mode == "text":
            chars = len(req["system"][0]["text"]) + sum(
                len(b.get("text", "")) for b in req["messages"][0]["content"]
            )
            tokens = int(chars / 3.5) + 2_600  # + the output schema
        else:
            raise ValueError("image and PDF inputs need count_tokens=True to estimate")
        total_in += tokens
        usage = Usage(input_tokens=tokens, output_tokens=output_tokens_per_doc)
        cost += cost_usd(extractor.model, usage, batch=batch)  # per document: long-prompt prices
    return Estimate(len(docs), total_in, output_tokens_per_doc * len(docs), cost, count_tokens)


class OverBudget(RuntimeError):
    pass


def guard(est: Estimate, max_usd: float) -> None:
    """Refuse a run whose estimate is above ``max_usd``."""
    if est.cost_usd > max_usd:
        raise OverBudget(f"estimated ${est.cost_usd:.4f} is above the ${max_usd:.2f} limit")
