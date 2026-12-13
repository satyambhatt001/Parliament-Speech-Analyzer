"""Tokenising and stop words for bilingual (Hindi + English) parliamentary text.

scikit-learn's default token pattern, \\b\\w\\w+\\b, breaks Devanagari words apart because
vowel signs (ा ि ी ु ...) are not "word" characters to the regex engine: "सरकार" would
become "सरक" + "र". We tokenise Devanagari runs and Latin runs separately instead.
"""
from __future__ import annotations

import re

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

TOKEN = re.compile(r"[ऀ-ॣ०-ॿ]+|[A-Za-z][A-Za-z\-]+")

# Common Hindi function words (postpositions, pronouns, auxiliaries, conjunctions).
HINDI_STOP = set("""
का के की को से में पर ने है हैं था थे थी थीं हो होता होती होते होना होगा होगी होंगे हुआ हुए हुई
और या तथा एवं व भी ही तो कि जो जिस जिसे जिन जिनके जिसके जिसकी उस उसे उसके उसकी उन उनके उनकी उन्होंने
यह ये वह वे इस इसे इसके इसकी इन इनके इनकी इसलिए क्योंकि लेकिन परंतु परन्तु किंतु अगर यदि तब जब
मैं मेरे मेरी मेरा हम हमारे हमारी हमारा हमें आप आपके आपकी आपका आपने तुम अपने अपनी अपना
कर करके करना करने करता करती करते करें किया किए गया गए गई गयी जा जाता जाती जाते जाए जाएगा रहा रहे रही
दिया दिए दी देना देने देता देते लिए लिया लेकर साथ बाद पहले तक द्वारा बारे बात बहुत सभी सब कुछ कोई कई
एक दो तीन नहीं न ना अब यहां यहाँ वहां वहाँ कैसे क्या क्यों कब कहां कहाँ ऐसे ऐसा ऐसी जैसे जैसा जैसी
सकता सकती सकते चाहिए चाहता चाहती चाहते रूप प्रति अंदर ऊपर नीचे वाले वाली वाला अधिक कम
""".split())

# Words of parliamentary procedure and address that every debate shares.
PROCEDURE_STOP = set("""
sir madam hon honourable honorable minister ministers speaker chairperson chairman member members
house sabha lok bill bills government shri smt shrimati kumari dr prof ji
discussion debate motion clause amendment amendments question questions answer reply
today year years time country india indian people thank thanks support state states
point points matter matters said say saying want like know think going let make
interruptions interruption crore crores lakh lakhs rupees rs uncorrected publication rjn
सभापति महोदय महोदया अध्यक्ष माननीय मंत्री मंत्रीजी सदस्य सदन सरकार श्री श्रीमती जी डॉ
विधेयक चर्चा प्रस्ताव संशोधन प्रश्न उत्तर धन्यवाद आज साल वर्ष देश भारत लोग लोगों राज्य राज्यों
बोलने मौका अवसर समय व्यवधान करोड़ लाख रुपये रुपए
""".split())

STOP_WORDS = sorted(set(ENGLISH_STOP_WORDS) | HINDI_STOP | PROCEDURE_STOP)


def tokenize(text: str) -> list[str]:
    text = text.replace("\u200d", "").replace("\u200c", "")  # zero-width joiners: "दिल्\u200dली"
    return [t.lower() for t in TOKEN.findall(text) if len(t) > 1]


# ---------------------------------------------------------------- OCR repair and quality
DEV_TOKEN = re.compile(r"[ऀ-ॿ]+")
_CONS = "[क-हक़-य़]"
_CLUSTER = f"{_CONS}़?(?:्{_CONS}़?)*"
# The vowel sign ि (i) is written before its consonant but stored after it. Some PDFs store
# it in visual order: "लेिकन" for लेकिन, "िदया" for दिया. In valid text ि always follows a
# consonant, so one that follows anything else is certainly misplaced and safe to move.
_MISPLACED_I = re.compile(f"(?<![क-हक़-य़़])ि({_CLUSTER})")
_LOOSE_NASAL = re.compile(r"(\S)\s+([ँं])")  # "है ंकि" -> "हैं कि"
# Sequences valid Hindi never contains: a word starting with a vowel sign or virama, a vowel
# sign right after ं/ँ ("मंी" for मंत्री), or two vowel signs in a row ("ेि").
_INVALID = re.compile("^[ा-्ँ-ः]|[ँं][ा-ौ]|[ा-ौ][ा-ौ]")
_SHORT_EN = set("a an the of to in is it be by on at as we he i sir and are for not has was but our all can you "
                "this that its his her out who how why new now one two may per act use did get got had let "
                "man men own put say see set she too way yes no so do go if me my or up us am".split())


def repair_devanagari(text: str) -> str:
    text = _LOOSE_NASAL.sub(r"\1\2 ", text)
    return _MISPLACED_I.sub(r"\1" + "ि", text)


def quality(text: str) -> tuple[float, float]:
    """(junk share, garbled-Hindi share) of a passage's tokens.

    junk: short Latin fragments that aren't English words ("Ss", "iS", "Ube") or letter-digit
    mixes ("9S"), typical of OCR run over images. garbled: Devanagari tokens with a sequence
    valid Hindi never has (see _INVALID), left by PDFs that lost or reordered letters.
    """
    toks = text.split()
    if not toks:
        return 1.0, 0.0
    junk = 0
    for t in toks:
        w = t.strip(".,;:!?()[]{}\"'“”‘’|।-–—*#")
        if not w:
            continue
        if re.fullmatch(r"[A-Za-z]{1,3}", w) and w.lower() not in _SHORT_EN:
            junk += 1
        elif re.search(r"[A-Za-z]", w) and re.search(r"\d", w):
            junk += 1
    dev = DEV_TOKEN.findall(text)
    garbled = sum(bool(_INVALID.search(t)) for t in dev) / len(dev) if len(dev) >= 15 else 0.0
    return junk / len(toks), garbled


def usable(text: str, max_junk: float = 0.2, max_garbled: float = 0.05) -> bool:
    junk, garbled = quality(text)
    return junk <= max_junk and garbled <= max_garbled


def invalid_share(texts) -> float:
    """Share of Devanagari words with an impossible letter sequence, across texts.

    Garbled Hindi comes from particular PDFs, so it is judged per debate: in the 17th Lok
    Sabha data ~280 debates score ~0 and ~50 score above 1%, with almost nothing between.
    In a flagged debate even valid-looking words are unreliable ("वष" for वर्ष, "रा पित"
    for राष्ट्रपति), so its Hindi passages are left out of the topic model.
    """
    total = bad = 0
    for t in texts:
        for w in DEV_TOKEN.findall(t):
            total += 1
            bad += bool(_INVALID.search(w))
    return bad / total if total >= 300 else 0.0


def mostly_hindi(text: str) -> bool:
    letters = [c for c in text if c.isalpha()]
    return bool(letters) and sum("\u0900" <= c <= "\u097f" for c in letters) / len(letters) > 0.5
