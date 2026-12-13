"""Turn speeches into passages for topic modelling.

A topic model works best on texts of similar length about one thing. Speeches range from
a 10-word interjection to a 10,000-word Budget reply, so we:
  * drop very short turns (interjections, "I introduce the Bill"),
  * split the rest into ~150-word passages,
  * cap the passages taken from any one speech, so a few huge speeches (or the rare
    OCR merge of several speeches) can't dominate the topics.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

# Formulaic sentences that carry no topic: moving, introducing, thanking the chair.
PROCEDURAL = re.compile(
    r"^(?:sir,?\s*)?i (?:beg to )?(?:move|introduce|rise)\b|"
    r"^(?:मैं )?(?:प्रस्ताव करता|विधेयक को पुर:?ःस्थापित)",
    re.I,
)


@dataclass
class Passage:
    speech_id: int
    idx: int
    text: str
    words: int


def split_passages(speech_id: int, text: str, target: int = 150, max_per_speech: int = 12,
                   min_words: int = 40) -> list[Passage]:
    words = text.split()
    if len(words) < min_words or (len(words) < 80 and PROCEDURAL.search(text)):
        return []
    n = max(1, round(len(words) / target))
    n_take = min(n, max_per_speech)
    size = len(words) / n
    # When capped, take passages spread evenly through the speech, not just its start.
    picks = sorted({int(i * n / n_take) for i in range(n_take)})
    out = []
    for k, i in enumerate(picks):
        chunk = words[int(i * size): int((i + 1) * size)]
        if len(chunk) >= min_words // 2:
            out.append(Passage(speech_id, k, " ".join(chunk), len(chunk)))
    return out


PASSAGE_SQL = """
SELECT s.speech_id, s.debate_id::text, s.text
FROM speeches s
WHERE s.role IN ('member', 'minister') AND s.word_count >= %(min_words)s
ORDER BY s.speech_id
"""
