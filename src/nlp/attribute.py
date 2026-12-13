"""Work out which MP gave each speech.

Each debate item already lists the MPs who took part, so a label only has to be matched
against that short list (often 5 to 100 people), not all 545 MPs. We compare both the
constituency and the name, in either script, via a script-neutral consonant skeleton:

    झंझारपुर  -> j n j r p r          Jhanjharpur -> j n j r p r
    केन्द्रपाड़ा -> k n d r p r       Kendrapara  -> k n d r p r

Vowels, aspiration (h) and doubled letters are dropped because Hindi and English
spellings disagree on exactly those, while consonants survive transliteration and OCR.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from difflib import SequenceMatcher

try:
    from rapidfuzz.fuzz import ratio as _ratio
except ImportError:

    def _ratio(a: str, b: str) -> float:
        return 100 * SequenceMatcher(None, a, b).ratio()


# Devanagari consonants -> Latin (vowel signs and virama are ignored on purpose).
CONSONANTS = {
    "क": "k", "ख": "kh", "ग": "g", "घ": "gh", "ङ": "n", "च": "ch", "छ": "chh", "ज": "j", "झ": "jh",
    "ञ": "n", "ट": "t", "ठ": "th", "ड": "d", "ढ": "dh", "ण": "n", "त": "t", "थ": "th", "द": "d",
    "ध": "dh", "न": "n", "प": "p", "फ": "ph", "ब": "b", "भ": "bh", "म": "m", "य": "y", "र": "r",
    "ल": "l", "ळ": "l", "व": "v", "श": "sh", "ष": "sh", "स": "s", "ह": "h",
}
NUKTA_FORMS = {"ड": "r", "ढ": "rh", "फ": "f", "ज": "z", "क": "k", "ख": "kh", "ग": "g"}
INDEPENDENT_VOWELS = {"अ": "a", "आ": "a", "इ": "i", "ई": "i", "उ": "u", "ऊ": "u", "ऋ": "ri",
                      "ए": "e", "ऐ": "ai", "ओ": "o", "औ": "au"}
NASALS = {"ं": "n", "ँ": "n"}
NUKTA = "़"
PRECOMPOSED = {"\u0958": "k", "\u0959": "kh", "\u095a": "g", "\u095b": "z",
               "\u095c": "r", "\u095d": "rh", "\u095e": "f"}

HONORIFICS = re.compile(
    r"\b(shri|shrimati|smt|sri|kumari|sushri|dr|prof|adv|sadhvi|swami|kunwar|sardar|mahant|ji)\b\.?",
    re.I,
)
HI_HONORIFICS = re.compile(r"^(श्रीमती|श्री|ीमती|ी(?=\s)|डॉ\.?|डा\.|डा(?=\s)|कुमारी|सुश्री|साध्वी|प्रो\.?|एडवोकेट|कुंवर|कुँवर|कुवर|स्वामी|सरदार|महंत)(?=[\s.])\.?\s*")


def romanize(text: str) -> str:
    """Rough Devanagari -> Latin, enough for skeleton comparison."""
    text = unicodedata.normalize("NFC", text)
    out = []
    chars = list(text)
    for i, ch in enumerate(chars):
        nxt = chars[i + 1] if i + 1 < len(chars) else ""
        if ch in CONSONANTS:
            out.append(NUKTA_FORMS.get(ch, CONSONANTS[ch]) if nxt == NUKTA else CONSONANTS[ch])
            out.append("a")  # inherent vowel; dropped later anyway
        elif ch in INDEPENDENT_VOWELS:
            out.append(INDEPENDENT_VOWELS[ch])
        elif ch in NASALS:
            out.append(NASALS[ch])
        elif ch in PRECOMPOSED:  # NFC normally splits these, but be safe
            out.append(PRECOMPOSED[ch])
            out.append("a")
        elif "ऀ" <= ch <= "ॿ":
            continue  # vowel signs, virama, nukta
        else:
            out.append(ch)
    return "".join(out)


def skeleton(text: str | None) -> str:
    if not text:
        return ""
    text = HI_HONORIFICS.sub("", text.strip())
    s = romanize(text).lower()
    s = HONORIFICS.sub(" ", s)
    s = re.sub(r"[^a-z ]", " ", s)
    words = []
    for w in s.split():
        w = w.replace("chh", "c").replace("ch", "c").replace("ph", "f").replace("sh", "s")
        w = w.replace("w", "v").replace("z", "j").replace("q", "k").replace("x", "ks")
        w = re.sub(r"(?<=[^aeiou])h", "", w)  # drop aspiration: bh->b, dh->d
        first, rest = w[:1], re.sub(r"[aeiouy]", "", w[1:])
        if first in "aeiou":
            first = ""  # initial vowels are spelt too inconsistently to help
        w = re.sub(r"(.)\1+", r"\1", first + rest)
        if w:
            words.append(w)
    return " ".join(words)


@dataclass
class Candidate:
    member_id: int
    names: list[str]  # name as in the debate list, plus the official name
    constituency: str | None = None


@dataclass
class Attribution:
    member_id: int | None
    score: float
    method: str | None


def _name_score(label_skel: str, cand_skels: list[str]) -> float:
    best = 0.0
    lw = set(label_skel.split())
    for c in cand_skels:
        cw = set(c.split())
        whole = _ratio(" ".join(sorted(lw)), " ".join(sorted(cw)))
        overlap = 100 * len(lw & cw) / max(1, min(len(lw), len(cw)))
        # Same name with words split differently: "सत्यपाल सिंह" / "Satya Pal Singh",
        # "Srikrishna" / "Sri Krishna". Compare with the spaces taken out.
        joined = max(_ratio(label_skel.replace(" ", ""), c.replace(" ", "")),
                     _ratio("".join(sorted(lw)), "".join(sorted(cw))))
        # One distinctive word on its own ("KANIMOZHI") that is a whole word of the name.
        single = 90.0 if len(lw) == 1 and len(next(iter(lw))) >= 4 and lw <= cw else 0.0
        best = max(best, whole, joined, single, overlap if min(len(lw), len(cw)) >= 2 else 0)
    return best


def attribute(name: str | None, constituency: str | None, candidates: list[Candidate],
              threshold: float = 80, margin: float = 8) -> Attribution:
    if not candidates or not (name or constituency):
        return Attribution(None, 0.0, None)
    scored = []
    c_skel, n_skel = skeleton(constituency), skeleton(name)
    if c_skel:
        # Each constituency has one MP, so a clear constituency match settles it,
        # whatever other MPs' names happen to look like.
        by_seat = [c for c in candidates if c.constituency and _ratio(c_skel, skeleton(c.constituency)) >= 85]
        if len({c.member_id for c in by_seat}) == 1:
            return Attribution(by_seat[0].member_id, 100.0, "constituency")
    for cand in candidates:
        cs = _ratio(c_skel, skeleton(cand.constituency)) if c_skel and cand.constituency else 0.0
        ns = _name_score(n_skel, [skeleton(n) for n in cand.names]) if n_skel else 0.0
        # A matching constituency is the strongest signal; the name breaks ties.
        scored.append((max(cs, ns) + 0.1 * min(cs, ns), cs, ns, cand.member_id))
    scored.sort(reverse=True)
    top = scored[0]
    second = scored[1][0] if len(scored) > 1 else 0.0
    if top[0] >= threshold and top[0] - second >= margin:
        method = "constituency" if top[1] >= top[2] else "name"
        return Attribution(top[3], round(top[0], 1), method)
    if len(candidates) == 1 and top[2] >= 60:
        # The debate lists a single MP and the name partly agrees (OCR garbled the rest,
        # e.g. "जनार्दन सिंह सीरियल" for Janardan Singh Sigriwal): take it.
        return Attribution(top[3], round(top[0], 1), "only_member")
    return Attribution(None, round(top[0], 1), None)
