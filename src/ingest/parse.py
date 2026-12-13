"""Turn a raw DSpace item into a clean, flat record."""
from __future__ import annotations

import re
from datetime import date

ROMAN = {"I": 1, "V": 5, "X": 10, "L": 50, "C": 100}


def roman_to_int(s: str | None) -> int | None:
    if not s:
        return None
    s = s.strip().upper()
    if s.isdigit():
        return int(s)
    if not s or any(c not in ROMAN for c in s):
        return None
    total = 0
    for i, c in enumerate(s):
        v = ROMAN[c]
        if i + 1 < len(s) and ROMAN[s[i + 1]] > v:
            total -= v
        else:
            total += v
    return total


def clean_name(name: str) -> str:
    """Collapse whitespace and normalise dot-spacing: 'S.M.  Banerjee' -> 'S. M. Banerjee'."""
    name = re.sub(r"\.(?=\S)", ". ", name.strip())
    return re.sub(r"\s+", " ", name)


def clean_text(s: str | None) -> str | None:
    if s is None:
        return None
    s = re.sub(r"\s+", " ", s).strip()
    return s.rstrip(".") or None


def parse_date(s: str | None) -> date | None:
    if not s:
        return None
    try:
        return date.fromisoformat(s[:10])
    except ValueError:  # a few records carry partial dates like "XX-2009"
        return None


def fallback_title(debate_type: str | None) -> str:
    """A handful of records have no title on the site; use the debate type instead."""
    return debate_type.replace("`", "'").title() if debate_type else "Untitled"


def _values(meta: dict, key: str) -> list[str]:
    return [v["value"] for v in meta.get(key, []) if v.get("value")]


def _first(meta: dict, key: str) -> str | None:
    vals = _values(meta, key)
    return vals[0] if vals else None


def parse_item(item: dict) -> dict:
    meta = item.get("metadata", {})
    ls = _first(meta, "dc.identifier.loksabhanumber")
    session_raw = _first(meta, "dc.identifier.sessionnumber")
    issued = parse_date(_first(meta, "dc.date.issued"))

    # Keep order (place) and drop duplicates.
    members = list(dict.fromkeys(clean_name(m) for m in _values(meta, "dc.contributor.members")))
    keywords = list(dict.fromkeys(clean_text(k) for k in _values(meta, "dc.identifier.keyword")))

    return {
        "uuid": item["uuid"],
        "handle": item.get("handle"),
        "title": clean_text(_first(meta, "dc.title") or item.get("name"))
        or fallback_title(_first(meta, "dc.type.debate")),
        "date": issued.isoformat() if issued else None,
        "lok_sabha": int(ls) if ls and ls.isdigit() else None,
        "session_raw": session_raw,
        "session": roman_to_int(session_raw),
        "category": _first(meta, "dc.type"),
        "debate_type": _first(meta, "dc.type.debate"),
        "question_type": _first(meta, "dc.type.question"),
        "ministry": _first(meta, "dc.contributor.ministry"),
        "language": _first(meta, "dc.language.iso"),
        "uri": _first(meta, "dc.identifier.uri"),
        "members": members,
        "keywords": [k for k in keywords if k],
        "last_modified": item.get("lastModified"),
    }
