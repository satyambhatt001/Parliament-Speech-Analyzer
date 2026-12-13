"""Split a debate's extracted text into speech turns.

The library text is OCR of the printed debates, in English and Hindi, e.g.

    SHRI BHARTRUHARI MAHTAB (CUTTACK): Sir, I rise to ...
    श्री रामप्रीत मंडल (झंझारपुर): सभापति महोदय, ...
    THE MINISTER OF STATE IN THE MINISTRY OF FINANCE ... (SHRI ANURAG SINGH THAKUR): ...
    HON. CHAIRPERSON: Mahtab Ji, please conclude.
    13/398                       <- page footer
    7/9/22, 12:28 PM             <- print timestamp
    14.23hrs                     <- time marker
    (Dr. (Prof.) Kirit P. Solanki in the Chair)

A leading '*' on a label marks a speech laid on the table; '#' marks a translation.
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field

DEVANAGARI = re.compile(r"[ऀ-ॿ]")

# ---- lines to drop -------------------------------------------------------------
FOOTER = re.compile(r"^\s*\d{1,4}\s*(?:/\s*\d{1,4})?\s*$")  # 13/398, or a bare page number
PRINT_STAMP = re.compile(r"^\s*[\d/ ]{3,12},?\s*\d{1,2}\s*:\s*\d{2}\s*[AP]\.?\s*M\.?\s*$", re.I)
URL_LINE = re.compile(r"^\s*(https?://|www\.)\S+\s*$", re.I)
# 2024-era print footers: "25/06/2024, 15:54 about:blank" and "about:blank 358/432"
BROWSER_FOOTER = re.compile(r"about:blank|^\s*\d{1,2}/\d{1,2}/\d{2,4},?\s*\d{1,2}:\d{2}(?:\s*[AP]\.?M\.?)?\s*$", re.I)
TIME_MARKER = re.compile(r"^\s*(\d{1,2})\s*[.:]?\s*([0-9O]{2})?\s*\d?\s*(?:hrs?|hours?|बजे)\b\.?\s*$", re.I)
CHAIR_NOTE = re.compile(r"^\s*\((?P<who>.+?)\s+(?:in the chair|पीठासीन हुए|पीठासीन हुईं|पीठासीन हुई)\)\s*$", re.I)
INTERRUPTION = re.compile(r"\.{0,3}\s*\(\s*(?:/|I)?nterruptions?\s*\)|\.{0,3}\s*\(\s*व्यवधान\s*\)", re.I)

# ---- speaker labels ------------------------------------------------------------
EN_START = (
    r"(?:SHRI|SHRIMATI|SMT|KUMARI|SUSHRI|DR|PROF|ADV|SADHVI|SWAMI|KUNWAR|SARDAR|MAHANT|COL|CAPT|"
    r"MAJ|GEN|LT|HON|THE|MINISTER|PRIME|DEPUTY|SPEAKER)\b"
)
HI_START = (
    r"(?:श्रीमती|श्री|डॉ|डा\.|डा(?=\s)|कुमारी|सुश्री|साध्वी|प्रोफेसर|प्रो\.|एडवोकेट|एड\.|कुंवर|कुँवर|स्वामी|सरदार|"
    r"महंत|माननीय|प्रधान मंत्री|कुवर)"
)
LABEL = re.compile(
    rf"^(?P<label>(?:{EN_START}|{HI_START})[^:।?!]{{0,280}}?)\s*:\s*(?P<rest>.*)$",
    re.S,
)
# Hindi minister labels start with the ministry, not an honorific:
# "संसदीय कार्य मंत्रालय में राज्य मंत्री ... (श्री अर्जुन राम मेघवाल):"
HI_MINISTER = re.compile(
    rf"^(?P<label>[^:।?!]{{0,280}}मंत्री[^:।?!]{{0,200}}\(\s*{HI_START}[^)]*\)\s*):\s*(?P<rest>.*)$", re.S
)
LEADING_JUNK = re.compile(r"^[\s*+#«»•·\-–—'\"`~^°@]+")
# Speaker-order markers printed before labels in newer texts: "*m102 SHRI RITESH PANDEY ..."
TURN_MARKER = re.compile(r"^\s*([*#]*)\s*m\d{1,3}\b\s*")
# OCR of the laid-on-table "*श्री": "+t", "+f", "«ft", "«Mf" before a Hindi name.
GARBLED_TITLE = re.compile(r"^[A-Za-z]{1,3}\s+(?=[\u0900-\u097F])")
# Newer Hindi texts lose conjunct letters: "श्री" prints as "ी", "श्रीमती" as "ीमती".
# Only trusted when a bracketed constituency follows, since body lines can start this way too.
BROKEN_HI = re.compile(r"^(?P<label>(?:्रीमती|्री|ीमती|ी)\s+[^:।?!()]{2,80}\([^)]{1,60}\)\s*):\s*(?P<rest>.*)$", re.S)

CHAIR_WORDS = re.compile(r"CHAIRPERSON|CHAIRMAN|SPEAKER|सभापति|अध्यक्ष|उपाध्यक्ष|पीठासीन", re.I)
MINISTER_WORDS = re.compile(r"MINISTER|मंत्री", re.I)
HONORIFIC = re.compile(
    rf"^(?:(?:{EN_START}|{HI_START}(?=[\s.]))\.?\s*(?:\(\s*(?:DR|PROF|डॉ|प्रो)\.?\s*\)\s*)?)+", re.I
)


@dataclass
class Speech:
    seq: int
    speaker_raw: str
    role: str  # member / minister / chair
    name: str | None
    constituency: str | None
    text: str = ""
    laid_on_table: bool = False
    translated: bool = False
    time_marker: str | None = None
    chair: str | None = None
    interruptions: int = 0
    word_count: int = 0
    language: str = "en"
    extra: dict = field(default_factory=dict)

    def as_dict(self) -> dict:
        d = asdict(self)
        d.pop("extra")
        return d


def is_noise(line: str) -> bool:
    return bool(FOOTER.match(line) or PRINT_STAMP.match(line) or URL_LINE.match(line)
                or (len(line) < 60 and BROWSER_FOOTER.search(line)))


def language_of(text: str) -> str:
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return "en"
    share = sum(bool(DEVANAGARI.match(c)) for c in letters) / len(letters)
    return "hi" if share > 0.6 else "en" if share < 0.1 else "mixed"


def _looks_like_label(label: str) -> bool:
    """Reject body sentences that merely start with 'Shri ...:' or 'श्री ...:'."""
    if DEVANAGARI.search(label):
        # Hindi: labels are short, or carry a constituency/name in brackets.
        return "(" in label or len(label) <= 60 or bool(MINISTER_WORDS.search(label))
    letters = [c for c in label if c.isalpha()]
    if not letters:
        return False
    upper = sum(c.isupper() for c in letters) / len(letters)
    return upper >= 0.85  # English labels are printed in capitals


def parse_label(label: str) -> tuple[str, str | None, str | None]:
    """-> (role, name, constituency)"""
    label = re.sub(r"\s+", " ", label).strip()
    label = re.sub(r"\(\s*(?:DR|PROF|डॉ|प्रो)\.?\s*\)", " ", label, flags=re.I)  # PROF. (DR.) X
    parens = re.findall(r"\(([^()]*)\)", label)
    if CHAIR_WORDS.search(label) and not MINISTER_WORDS.search(label) and label.upper().startswith(
        ("HON", "THE", "माननीय", "DEPUTY", "SPEAKER")
    ):
        return "chair", None, None
    if re.match(r"^(?:माननीय|HON\.?)\s", label, re.I) and "(" not in label and len(label.split()) <= 3:
        # OCR mangles the chair's title ("माननीय सभापित", "माननीय अ", "माननीय अध्यM"),
        # but "माननीय <one or two words>" with no constituency is always the chair.
        return "chair", None, None
    if MINISTER_WORDS.search(label) and parens:
        # Name of the minister is in the last bracket.
        return "minister", _strip_honorific(parens[-1]), None
    name_part = re.split(r"\(", label, maxsplit=1)[0]
    constituency = parens[-1].strip(" ;,.") if parens else None
    if label.count("(") > label.count(")"):  # OCR lost the closing bracket
        constituency = label.rsplit("(", 1)[1].strip(" ;,.") or constituency
    if constituency and re.fullmatch(r"(?:DR|PROF|डॉ|प्रो)\.?", constituency, re.I):
        constituency = None
    role = "minister" if MINISTER_WORDS.search(label) else "member"
    return role, _strip_honorific(name_part), constituency or None


def _strip_honorific(s: str) -> str:
    s = s.strip()
    # "श्री श्री रंग आप्पा बारणे" is Shri Shrirang Appa Barne: the second Shri is his name.
    twice = re.match(r"^(श्री|SHRI)\.?\s+(श्री|SHRI)\s+(\S+)(.*)$", s, re.I | re.S)
    if twice:
        return re.sub(r"\s+", " ", twice.group(2) + twice.group(3) + twice.group(4)).strip(" .,;")
    s = HONORIFIC.sub("", s).strip(" .,;")
    s = re.sub(r"^(?:्रीमती|्री|ीमती|ी)\s+", "", s)  # titles with lost conjuncts
    return re.sub(r"\s+", " ", s)


def match_label(line: str):
    """Return (label, rest, laid, translated) if the line opens a new speech, else None."""
    line = re.sub(r"\s*;\s*\)", ")", line)  # OCR: "(मेहसाणा;):" -> "(मेहसाणा):"
    line = TURN_MARKER.sub(r"\1", line)
    lead = LEADING_JUNK.match(line)
    marks = lead.group(0) if lead else ""
    body = line[len(marks):]
    if marks.strip() and (g := GARBLED_TITLE.match(body)):
        # "+t सुनील कुमार सिंह (चतरा):" - the laid-on-table "*श्री" read by OCR as "+t"
        body = "ी " + body[g.end():]
    for rx in (LABEL, HI_MINISTER, BROKEN_HI):
        m = rx.match(body)
        if m and _looks_like_label(m.group("label")):
            laid = any(c in marks for c in "*+«")
            return m.group("label").strip(), m.group("rest").strip(), laid, "#" in marks
    return None


CONTROL_CHARS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


def segment(text: str) -> list[Speech]:
    # The OCR text contains stray NUL and other control characters, which Postgres
    # refuses to store; drop them before anything else.
    text = CONTROL_CHARS.sub("", text)
    speeches: list[Speech] = []
    current: Speech | None = None
    time_marker = chair = None
    buf: list[str] = []

    def flush():
        if current is None:
            return
        body = " ".join(buf)
        current.interruptions = len(INTERRUPTION.findall(body))
        body = INTERRUPTION.sub(" ", body)
        body = re.sub(r"(\w)-\s+(\w)", r"\1\2", body)  # re-join words hyphenated across lines
        body = re.sub(r"\s+", " ", body).strip()
        current.text = body
        current.word_count = len(body.split())
        current.language = language_of(body)
        if body or current.role == "chair":
            speeches.append(current)

    lines = []
    for raw in text.splitlines():
        line = raw.strip()
        if lines and lines[-1].endswith("(") and line:
            lines[-1] = lines[-1] + line  # "SHRIMATI X (" / "JAMNAGAR): ..."
        elif line.startswith(":") and lines:
            # The OCR often puts a label's colon on a line of its own:
            # "डॉ. निशिकान्त दुबे (गोड्डा)" / ":" / "मैं प्रस्ताव करता हूं ..."
            lines[-1] = lines[-1] + " " + line
        elif line:
            lines.append(line)

    for line in lines:
        if not line or is_noise(line):
            continue
        if (t := TIME_MARKER.match(line)):
            time_marker = f"{int(t.group(1)):02d}:{(t.group(2) or '00').replace('O', '0')}"
            continue
        if (c := CHAIR_NOTE.match(line)):
            chair = re.sub(r"\s+", " ", c.group("who")).strip()
            continue
        hit = match_label(line)
        if hit:
            flush()
            label, rest, laid, translated = hit
            role, name, constituency = parse_label(label)
            current = Speech(
                seq=len(speeches), speaker_raw=re.sub(r"\s+", " ", label), role=role, name=name,
                constituency=constituency, laid_on_table=laid, translated=translated,
                time_marker=time_marker, chair=chair,
            )
            buf = [rest] if rest else []
        elif current is not None:
            buf.append(line)
    flush()
    for i, s in enumerate(speeches):
        s.seq = i
    return speeches
