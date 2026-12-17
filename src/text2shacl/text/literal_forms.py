"""Lexical forms, deterministically.

``lexically_valid``: whether a lexical form is valid for one of Text2SHACL's literal datatype names (STRING, INTEGER,
DECIMAL, BOOLEAN, DATE, DATETIME): the forms the semantic contract and the supplementary values accept, nothing wider.

``xsd_lexically_valid``: whether a lexical form is in the XSD 1.1 lexical space of a value datatype name (the ten
``ValueDatatypeName``), as an RDF 1.1 literal's lexical form is read: exactly, with no whitespace processing and no
conversion to a Python value (Python accepts ``1_000``, ``Infinity`` or ``2026-W01-1``; XSD does not). STRING,
LANG_STRING and ANY_URI have no lexical restriction (XSD 1.1: every string is an xsd:anyURI lexical form).
"""

from __future__ import annotations

import re
from datetime import date, datetime


def lexically_valid(form: str, datatype: str) -> bool:
    if datatype == "INTEGER":
        return re.fullmatch(r"[+-]?\d+", form) is not None
    if datatype == "DECIMAL":
        return re.fullmatch(r"[+-]?(\d+(\.\d*)?|\.\d+)", form) is not None
    if datatype == "BOOLEAN":
        return form in ("true", "false")
    try:
        if datatype == "DATE":
            date.fromisoformat(form)
        elif datatype == "DATETIME":
            datetime.fromisoformat(form)
    except ValueError:
        return False
    return True


# XSD 1.1 Part 2 lexical spaces (section 3.3), ASCII digits only.
_DECIMAL = r"[+-]?([0-9]+(\.[0-9]*)?|\.[0-9]+)"
_YEAR_MONTH_DAY = r"(?P<year>-?([1-9][0-9]{3,}|0[0-9]{3}))-(?P<month>0[1-9]|1[0-2])-(?P<day>0[1-9]|[12][0-9]|3[01])"
_TIMEZONE = r"(Z|[+-]((0[0-9]|1[0-3]):[0-5][0-9]|14:00))?"
_XSD_LEXICAL = {
    "INTEGER": re.compile(r"[+-]?[0-9]+"),
    "DECIMAL": re.compile(_DECIMAL),
    "FLOAT": re.compile(rf"({_DECIMAL}([Ee][+-]?[0-9]+)?|[+-]?INF|NaN)"),
    "DOUBLE": re.compile(rf"({_DECIMAL}([Ee][+-]?[0-9]+)?|[+-]?INF|NaN)"),
    "BOOLEAN": re.compile(r"true|false|1|0"),
    "DATE": re.compile(_YEAR_MONTH_DAY + _TIMEZONE),
    "DATETIME": re.compile(_YEAR_MONTH_DAY + r"T(([01][0-9]|2[0-3]):[0-5][0-9]:[0-5][0-9](\.[0-9]+)?|24:00:00(\.0+)?)"
                           + _TIMEZONE),
}
_NO_LEXICAL_RULE = ("STRING", "LANG_STRING", "ANY_URI")


def _day_exists(year: str, month: int, day: int) -> bool:
    """XSD's day-of-month constraint, proleptic Gregorian (year 0000 is a leap year in XSD 1.1). Leap years repeat
    every 400 years and 10000 is a multiple of 400, so the last four digits decide (a year has no digit bound)."""
    year = int(year[:1] + year[-4:]) if year.startswith("-") else int(year[-4:])
    if month == 2:
        return day <= (29 if year % 4 == 0 and (year % 100 != 0 or year % 400 == 0) else 28)
    return day <= (30 if month in (4, 6, 9, 11) else 31)


def xsd_lexically_valid(form: str, datatype: str) -> bool:
    if datatype in _NO_LEXICAL_RULE:
        return True
    match = _XSD_LEXICAL[datatype].fullmatch(form)
    if match is None:
        return False
    if datatype in ("DATE", "DATETIME"):
        return _day_exists(match["year"], int(match["month"]), int(match["day"]))
    return True
