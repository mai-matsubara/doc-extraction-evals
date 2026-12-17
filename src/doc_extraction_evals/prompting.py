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
PROMPT_VERSION = "v1"

_JSON_TYPE = {
    "money": "number",
    "number": "number",
    "bool": "boolean",
}

# Only schema features that structured outputs accept: no minimum/maximum, no
# pattern, nullable values written as anyOf with null.
NULL = {"type": "null"}
EVIDENCE = {
    "anyOf": [
        {
            "type": "object",
            "properties": {
                "page": {"type": "integer", "description": "1-based page number"},
                "quote": {"type": "string"},
            },
            "required": ["page", "quote"],
            "additionalProperties": False,
        },
        NULL,
    ]
}


def _value_schema(spec: FieldSpec, style: SchemaStyle) -> dict[str, Any]:
    if spec.type == "enum":
        base: dict[str, Any] = {"type": "string", "enum": list(spec.values or [])}
    elif spec.type == "date":
        base = {"type": "string", "format": "date"}
    else:
        base = {"type": _JSON_TYPE.get(spec.type, "string")}
    schema: dict[str, Any] = {"anyOf": [base, NULL]}
    if style == "described":
        schema["description"] = spec.description
    return schema


def _field_schema(spec: FieldSpec, style: SchemaStyle) -> dict[str, Any]:
    return {
        "type": "object",
        "properties": {
            "value": _value_schema(spec, style),
            "evidence": EVIDENCE,
            "confidence": {"type": "number", "description": "0 to 1"},
        },
        "required": ["value", "evidence", "confidence"],
        "additionalProperties": False,
    }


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
            "If the document does not state a field, return null for its value and its evidence. "
            "Do not compute or guess values that are not printed."
        ),
        "Write dates as YYYY-MM-DD and amounts as plain numbers without currency symbols.",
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
