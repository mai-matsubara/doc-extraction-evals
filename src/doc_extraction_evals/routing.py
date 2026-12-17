"""Review routing: which extracted fields may skip human review (ADR-0005).

A field is accepted automatically only if it passes every test the policy turns
on. The tests use nothing but the document and the prediction (no gold), so the
same function runs in production and in evaluation. Evaluation then measures
how many fields each policy accepts and how many of those are wrong.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from doc_extraction_evals.pack import RoutingPolicy

# From "accept everything" to the strictest policy; each level adds one test.
ROUTING_LEVELS: list[tuple[str, RoutingPolicy]] = [
    (
        "accept every non-null value",
        RoutingPolicy(
            require_grounded_quote=False,
            require_value_in_quote=False,
            require_checks_pass=False,
            require_settled_dates=False,
        ),
    ),
    (
        "+ quote found on the page",
        RoutingPolicy(
            require_value_in_quote=False, require_checks_pass=False, require_settled_dates=False
        ),
    ),
    (
        "+ value appears in the quote",
        RoutingPolicy(require_checks_pass=False, require_settled_dates=False),
    ),
    ("+ consistency checks pass", RoutingPolicy(require_settled_dates=False)),
    ("+ two-way numeric dates settled by the document", RoutingPolicy()),
]


def accepted(row: Mapping[str, Any], policy: RoutingPolicy) -> bool:
    """``row`` needs pred, required, quote_found, value_in_quote, checks_ok and,
    for dates, date_reading_ok (rows recorded before it existed count as settled)."""
    if row["pred"] is None:
        return policy.accept_null_for_optional and not row["required"]
    if policy.require_grounded_quote and not row["quote_found"]:
        return False
    if (
        policy.require_grounded_quote
        and not policy.accept_loose_quotes
        and row.get("quote_match") == "loose"
    ):
        return False
    if policy.require_value_in_quote and not row["value_in_quote"]:
        return False
    if policy.require_checks_pass and row["checks_ok"] is False:
        return False
    return not (policy.require_settled_dates and row.get("date_reading_ok") is False)
