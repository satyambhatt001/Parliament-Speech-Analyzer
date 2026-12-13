"""Match MP names from debate records to the official member directory.

The two sources spell names differently:
    debates:    "S. Jagathratchakan"     directory: "Dr. S Jagathratchakan"
    debates:    "A. Raja"                directory: "Raja A"
    debates:    "Umesh Jadhav"           directory: "Umesh G. Jadhav"
    debates:    "Ajay Misra (TENI)"      directory: "Ajay Misra"

Strategy, most to least strict. The first rule that gives exactly one candidate wins:
    1. alias      a manual mapping in data/manual/member_aliases.csv
    2. exact      same set of name tokens (order-free, so "Raja A" == "A. Raja")
    3. no_initials same tokens once single-letter initials are dropped
    4. subset     one name's full words are contained in the other's (at least 2 words)
    5. fuzzy      similarity of the full words >= 84, at least 8 points ahead of the runner-up
Initials, when both sides have them, must not contradict ("K. Jayakumar" != "J. Jayakumar").
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from difflib import SequenceMatcher

try:
    from rapidfuzz.fuzz import token_sort_ratio as _ratio
except ImportError:  # rapidfuzz is faster, difflib works too

    def _ratio(a: str, b: str) -> float:
        return 100 * SequenceMatcher(None, " ".join(sorted(a.split())), " ".join(sorted(b.split()))).ratio()


TITLES = {
    "shri", "shrimati", "smt", "sri", "srimati", "kumari", "sushri", "km", "ms", "mr", "mrs",
    "dr", "prof", "professor", "adv", "advocate", "col", "colonel", "capt", "captain", "maj",
    "major", "gen", "general", "lt", "retd", "rtd", "er", "sardar", "thiru", "selvi", "kunwar",
    "sadhvi", "swami", "mahant",
}  # dropped from both sides, so "Kunwar Danish Ali" still matches itself


@dataclass(frozen=True)
class NameKey:
    words: frozenset  # tokens longer than one letter
    initials: frozenset  # single-letter tokens

    @property
    def all(self) -> frozenset:
        return self.words | self.initials

    @property
    def text(self) -> str:
        return " ".join(sorted(self.words))


def name_variants(name: str) -> list[str]:
    """'T. Sumathy (A) Thamizhachi Thangapandian' -> the full name plus each side of the alias."""
    variants = []
    parts = re.split(r"\(\s*a\s*\)|\balias\b", name, flags=re.I)
    if len(parts) > 1:
        variants.append(" ".join(parts))
        variants.extend(p for p in parts if p.strip())
    else:
        variants.append(name)
    # Bracketed nicknames: "Ajay Misra (TENI)" -> also try "Ajay Misra"
    out = []
    for v in variants:
        out.append(v)
        stripped = re.sub(r"\([^)]*\)", " ", v)
        if stripped != v:
            out.append(stripped)
    return list(dict.fromkeys(o.strip() for o in out if o.strip()))


def make_key(name: str) -> NameKey:
    tokens = [t for t in re.findall(r"[a-z]+", name.lower()) if t not in TITLES]
    return NameKey(
        words=frozenset(t for t in tokens if len(t) > 1),
        initials=frozenset(t for t in tokens if len(t) == 1),
    )


def initials_compatible(a: NameKey, b: NameKey) -> bool:
    """Initials may be missing on one side, but must not clash when both have them.
    An initial on one side may also stand for a full word on the other ('Umesh G.' ~ 'Umesh Gopal')."""
    if not a.initials or not b.initials:
        return True
    if a.initials & b.initials:
        return True
    # Only words the other name lacks can be what an initial stands for, so the shared
    # surname "Jayakumar" can't make "J." look like a match for "K. Jayakumar".
    a_ok = all(any(w.startswith(i) for w in b.words - a.words) for i in a.initials)
    b_ok = all(any(w.startswith(i) for w in a.words - b.words) for i in b.initials)
    return a_ok or b_ok


# Codes allowed in the mpsno column of member_aliases.csv instead of a number.
SPECIAL_CODES = {
    "RS": "rajya_sabha",  # Rajya Sabha minister answering in the Lok Sabha
    "OFFICIAL": "official",  # Secretary-General and other staff
    "EXCLUDE": "excluded",  # reviewed: do not link this name to anyone
}
NON_MEMBER_METHODS = {"rajya_sabha", "official"}


@dataclass
class Match:
    mpsno: int | None
    method: str | None
    score: float
    best_guess: str | None = None


class MemberMatcher:
    def __init__(self, directory: list[dict], aliases: dict[str, int | str] | None = None, threshold: float = 84):
        """directory: dicts with at least 'mpsno' and 'name'."""
        self.threshold = threshold
        self.aliases = {k.strip().lower(): v for k, v in (aliases or {}).items()}
        self.entries = []  # (mpsno, display name, NameKey)
        for d in directory:
            for v in name_variants(d["name"]):
                self.entries.append((d["mpsno"], d["name"], make_key(v)))
        self.by_name = {}
        for mpsno, name, _ in self.entries:
            self.by_name.setdefault(mpsno, name)

    @staticmethod
    def _unique(hits) -> int | None:
        ids = {h[0] for h in hits}
        return ids.pop() if len(ids) == 1 else None

    def match(self, name: str) -> Match:
        alias = self.aliases.get(name.strip().lower())
        if isinstance(alias, int):
            return Match(alias, "alias", 100.0)
        if alias in SPECIAL_CODES:  # reviewed by hand: not a Lok Sabha MP, or a blocked match
            return Match(None, SPECIAL_CODES[alias], 0.0)

        keys = [make_key(v) for v in name_variants(name)]
        keys = [k for k in keys if k.words]
        if not keys:
            return Match(None, None, 0.0)

        rules = [
            ("exact", lambda k, e: k.all == e.all),
            ("no_initials", lambda k, e: k.words == e.words and initials_compatible(k, e)),
            (
                "subset",
                lambda k, e: min(len(k.words), len(e.words)) >= 2
                and (k.words <= e.words or e.words <= k.words)
                and initials_compatible(k, e),
            ),
        ]
        for method, rule in rules:
            for k in keys:
                hit = self._unique([e for e in self.entries if rule(k, e[2])])
                if hit:
                    return Match(hit, method, 100.0)

        # Fuzzy: best score per MP, must clear the threshold and beat the runner-up clearly.
        best: dict[int, float] = {}
        for k in keys:
            for mpsno, _, e in self.entries:
                if not initials_compatible(k, e):
                    continue
                s = _ratio(k.text, e.text)
                if s > best.get(mpsno, 0):
                    best[mpsno] = s
        if not best:
            return Match(None, None, 0.0)
        ranked = sorted(best.items(), key=lambda t: -t[1])
        top_id, top = ranked[0]
        second = ranked[1][1] if len(ranked) > 1 else 0
        if top >= self.threshold and top - second >= 8:
            return Match(top_id, "fuzzy", round(top, 1))
        return Match(None, None, round(top, 1), best_guess=self.by_name.get(top_id))
