"""Parsing and normalisation for typed field comparison (ADR-0003).

Every comparison goes through these functions, so "is 1.234,50 € the same as
1234.5?" has one answer in one place. Parsers return ``None`` when they cannot
read a value; callers decide what that means.
"""

from __future__ import annotations

import datetime as dt
import re
import unicodedata
from decimal import Decimal, InvalidOperation

MONTHS = {
    m: i
    for i, m in enumerate(
        ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"], 1
    )
}
CURRENCY_SYMBOLS = {"$": "USD", "€": "EUR", "£": "GBP", "¥": "JPY"}
CURRENCY_CODES = {"USD", "EUR", "GBP", "JPY", "CAD", "AUD", "CHF"}
LEGAL_SUFFIXES = {"inc", "llc", "ltd", "co", "corp", "gmbh", "plc", "sa", "sarl", "bv", "ag", "kk"}

_MONEY_TOKEN = re.compile(r"\(?-?[$€£¥]?\s?-?\d(?:[\d.,]*\d)?(?:\s?[$€£¥])?\)?")
_WS = re.compile(r"\s+")
_PUNCT = re.compile(r"[^\w\s]")


def fold(s: str) -> str:
    """Unicode-normalise, casefold and collapse whitespace."""
    return _WS.sub(" ", unicodedata.normalize("NFKC", s).casefold()).strip()


def squash(s: str) -> str:
    """``fold`` without any whitespace: for matching text across line breaks."""
    return _WS.sub("", fold(s))


# --------------------------------------------------------------------------- numbers


def parse_decimal(value: object) -> Decimal | None:
    """Read a number or amount: 1,234.50 / 1.234,50 / $1,234.50 / (12.00) / -€5."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, int | float | Decimal):
        return Decimal(str(value))
    s = unicodedata.normalize("NFKC", str(value)).strip()
    negative = s.startswith("(") and s.endswith(")") or "-" in s[:3] or "−" in s[:3]
    s = re.sub(r"[^\d.,]", "", s)
    if not s or not any(ch.isdigit() for ch in s):
        return None
    if "," in s and "." in s:
        dec = "," if s.rfind(",") > s.rfind(".") else "."
    elif "," in s:
        # One comma followed by exactly 1-2 digits at the end is a decimal comma.
        dec = "," if re.search(r",\d{1,2}$", s) and s.count(",") == 1 else None
    elif "." in s:
        dec = "." if not re.fullmatch(r"\d{1,3}(\.\d{3})+", s) else None
    else:
        dec = None
    if dec is None:
        digits = s.replace(",", "").replace(".", "")
    else:
        whole, _, frac = s.rpartition(dec)
        digits = whole.replace(",", "").replace(".", "") + "." + frac
    try:
        d = Decimal(digits)
    except InvalidOperation:
        return None
    return -d if negative else d


def amounts_in(text: str) -> list[Decimal]:
    """All amounts printed in ``text`` (absolute values)."""
    out = []
    for tok in _MONEY_TOKEN.findall(text):
        d = parse_decimal(tok)
        if d is not None:
            out.append(abs(d))
    return out


# --------------------------------------------------------------------------- dates


def parse_date(value: object) -> dt.date | None:
    """Unambiguous dates only: ISO, 'March 4, 2026', '4 Mar 2026'. Numeric d/m/y is ambiguous
    and returns None here; see :func:`date_candidates`."""
    if value is None:
        return None
    if isinstance(value, dt.date):
        return value
    s = fold(str(value)).replace(",", " ")
    m = re.fullmatch(r"(\d{4})-(\d{1,2})-(\d{1,2})", s)
    if m:
        return _mk(int(m[1]), int(m[2]), int(m[3]))
    m = re.fullmatch(r"([a-z]+)\.?\s+(\d{1,2})\s+(\d{4})", s)
    if m and m[1][:3] in MONTHS:
        return _mk(int(m[3]), MONTHS[m[1][:3]], int(m[2]))
    m = re.fullmatch(r"(\d{1,2})\s+([a-z]+)\.?\s+(\d{4})", s)
    if m and m[2][:3] in MONTHS:
        return _mk(int(m[3]), MONTHS[m[2][:3]], int(m[1]))
    return None


def date_candidates(text: str) -> set[dt.date]:
    """Every date ``text`` could mean. 04/03/2026 yields both 4 March and 3 April."""
    out: set[dt.date] = set()
    s = fold(text).replace(",", " ")
    for m in re.finditer(r"\d{4}-\d{1,2}-\d{1,2}", s):
        if d := parse_date(m[0]):
            out.add(d)
    for m in re.finditer(r"([a-z]+)\.?\s+(\d{1,2})\s+(\d{4})|(\d{1,2})\s+([a-z]+)\.?\s+(\d{4})", s):
        if d := parse_date(m[0]):
            out.add(d)
    for m in re.finditer(r"\b(\d{1,2})[/.](\d{1,2})[/.](\d{4})\b", s):
        a, b, y = int(m[1]), int(m[2]), int(m[3])
        for d in (_mk(y, b, a), _mk(y, a, b)):
            if d:
                out.add(d)
    return out


_NUMERIC_DATE = re.compile(r"\b(\d{1,2})[/.](\d{1,2})[/.](\d{4})\b")


def numeric_date_order(text: str) -> str | None:
    """The day/month order a document uses for numeric dates, if it shows one.

    "dmy" if some date has a first number above 12 (it must be the day), "mdy"
    if some date has a second number above 12, None if no date settles it or
    the document uses both orders.
    """
    orders = set()
    for m in _NUMERIC_DATE.finditer(text):
        a, b = int(m[1]), int(m[2])
        if a > 12 >= b:
            orders.add("dmy")
        elif b > 12 >= a:
            orders.add("mdy")
    return orders.pop() if len(orders) == 1 else None


def date_reading_ok(value: dt.date, quote: str, order: str | None) -> bool | None:
    """Is ``value`` a safe reading of the numeric date in ``quote``?

    None when the quote has no numeric date that could be read two ways.
    Otherwise True only when the document's order (``numeric_date_order``)
    is known and ``value`` is the reading under that order. An ambiguous date
    in a document that does not settle the order is never safe to accept.
    """
    verdict = None
    for m in _NUMERIC_DATE.finditer(fold(quote)):
        a, b, y = int(m[1]), int(m[2]), int(m[3])
        if a == b or a > 12 or b > 12:
            continue  # only one reading
        mdy, dmy = _mk(y, a, b), _mk(y, b, a)
        if value not in (mdy, dmy):
            continue  # this date in the quote is not the value
        if order is None:
            return False
        verdict = value == (mdy if order == "mdy" else dmy)
    return verdict


def _mk(y: int, m: int, d: int) -> dt.date | None:
    try:
        return dt.date(y, m, d)
    except ValueError:
        return None


# --------------------------------------------------------------------------- names, ids, codes


def norm_name(value: object) -> str:
    """Company or person name: casefold, drop punctuation and a trailing legal suffix."""
    tokens = _PUNCT.sub(" ", fold(str(value))).split()
    while len(tokens) > 1 and tokens[-1] in LEGAL_SUFFIXES:
        tokens.pop()
    return " ".join(tokens)


def norm_id(value: object) -> str:
    """Identifier: casefold, no whitespace, unify dash-like characters."""
    return re.sub(r"[‐-―−]", "-", squash(str(value)))


def norm_text(value: object) -> str:
    return " ".join(_PUNCT.sub(" ", fold(str(value))).split())


def parse_currency(value: object) -> str | None:
    if value is None:
        return None
    s = unicodedata.normalize("NFKC", str(value)).strip()
    if s.upper() in CURRENCY_CODES:
        return s.upper()
    for sym, code in CURRENCY_SYMBOLS.items():
        if sym in s:
            return code
    m = re.search(r"\b([A-Z]{3})\b", s.upper())
    return m[1] if m and m[1] in CURRENCY_CODES else None


def parse_bool(value: object) -> bool | None:
    if isinstance(value, bool):
        return value
    s = fold(str(value))
    if s in {"true", "yes", "y", "1"}:
        return True
    if s in {"false", "no", "n", "0"}:
        return False
    return None
