"""Output schema and instructions for model-based extractors, built from a pack.

Two schema styles are compared in the evaluation:

- ``bare``: field names and JSON types only.
- ``described``: adds each field's description from the pack (what it is, what it
  is not, when it should be null).

Every field is ``{value, evidence: {page, quote} | null, confidence}``, so a model
must say where it read each value; the evidence checks then test that claim.
No model is called here.
"""

from __future__ import annotations

from typing import Any, Literal

from doc_extraction_evals.pack import DocTypeSpec, FieldSpec, Pack

SchemaStyle = Literal["bare", "described"]
PROMPT_VERSION = "v3"  # v3: value/page/quote strings (grammar limits)

_JSON_TYPE = {
    "money": "number",
    "number": "number",
    "bool": "boolean",
}

# Structured outputs compile the schema into a grammar, with limits: at most
# 16 nullable or union-typed parameters, and a bounded grammar size. An
# invoice with line items exceeds both if every field is a typed, nullable
# object. So each field is three plain parameters: the value written as a
# string ("" when absent), the page (0 when absent) and the quote ("" when
# absent). Values are parsed by type when scored, as any extractor's are.
# ``to_prediction`` turns this back into the prediction shape.


def _value_schema(spec: FieldSpec, style: SchemaStyle) -> dict[str, Any]:
    schema: dict[str, Any] = {"type": "string"}
    if style == "described":
        hint = spec.description
        if spec.type == "enum":
            hint += f" One of: {', '.join(spec.values or [])}."
        schema["description"] = hint
    return schema


def _field_schema(spec: FieldSpec, style: SchemaStyle) -> dict[str, Any]:
    return {
        "type": "object",
        "properties": {
            "value": _value_schema(spec, style),
            "page": {"type": "integer"},
            "quote": {"type": "string"},
        },
        "required": ["value", "page", "quote"],
        "additionalProperties": False,
    }


def _to_field(raw: dict[str, Any]) -> dict[str, Any]:
    value = raw.get("value")
    if isinstance(value, str) and not value.strip():
        value = None
    page, quote = raw.get("page") or 0, str(raw.get("quote") or "")
    has_quote = value is not None and page >= 1 and quote.strip()
    return {
        "value": value,
        "evidence": {"page": page, "quote": quote} if has_quote else None,
        "confidence": None,
    }


def to_prediction(data: dict[str, Any]) -> dict[str, Any]:
    """Model output (``output_schema`` shape) to the prediction shape."""
    out: dict[str, Any] = {
        "fields": {k: _to_field(v) for k, v in (data.get("fields") or {}).items()}
    }
    if data.get("line_items") is not None:
        out["line_items"] = [
            {k: _to_field(v) for k, v in item.items()} for item in data["line_items"]
        ]
    return out


def output_schema(dt: DocTypeSpec, style: SchemaStyle = "described") -> dict[str, Any]:
    fields = {name: _field_schema(spec, style) for name, spec in dt.fields.items()}
    schema: dict[str, Any] = {
        "type": "object",
        "properties": {
            "fields": {
                "type": "object",
                "properties": fields,
                "required": list(fields),
                "additionalProperties": False,
            }
        },
        "required": ["fields"],
        "additionalProperties": False,
    }
    if dt.line_items is not None:
        item = {name: _field_schema(spec, style) for name, spec in dt.line_items.fields.items()}
        schema["properties"]["line_items"] = {
            "type": "array",
            "items": {
                "type": "object",
                "properties": item,
                "required": list(item),
                "additionalProperties": False,
            },
        }
        if style == "described":
            schema["properties"]["line_items"]["description"] = dt.line_items.description
        schema["required"].append("line_items")
    return schema


def instructions(pack: Pack, doc_type: str, style: SchemaStyle = "described") -> str:
    """System prompt for one document type. Stable text, so it can be prompt-cached."""
    dt = pack.doc_type(doc_type)
    lines = [
        f"You extract fields from a {doc_type}: {dt.description}",
        "Return JSON that matches the given schema.",
        (
            "For every field give the value, the page number and a short quote copied exactly "
            "from the document that contains the value."
        ),
        (
            "If the document does not state a field, use an empty value, page 0 and an empty "
            "quote. Do not compute or guess values that are not printed."
        ),
        (
            "Write every value as text: dates as YYYY-MM-DD, amounts as plain numbers without "
            "currency symbols or thousands separators (1234.50), currencies as ISO codes."
        ),
    ]
    if any(spec.type == "clause" for spec in dt.fields.values()):
        lines.append(
            "For clause fields, the value is the clause text itself, copied from the document; "
            "the quote is the same text or its first sentence."
        )
    if style == "described":
        lines.append("Fields:")
        lines += [f"- {name}: {spec.description}" for name, spec in dt.fields.items()]
    return "\n".join(lines)
