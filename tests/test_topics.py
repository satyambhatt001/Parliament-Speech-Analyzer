import re

import numpy as np
import pytest

from src.nlp.passages import split_passages
from src.nlp.textproc import STOP_WORDS, tokenize


def test_tokenize_keeps_devanagari_words_whole():
    assert tokenize("सरकार किसानों की आय दोगुनी करेगी") == ["सरकार", "किसानों", "की", "आय", "दोगुनी", "करेगी"]
    # scikit-learn's default pattern would cut these words at every vowel sign:
    assert re.findall(r"(?u)\b\w\w+\b", "सरकार") != ["सरकार"]
    assert tokenize("Farmers' income, MSP and दिल्‍ली") == ["farmers", "income", "msp", "and", "दिल्ली"]


def test_stop_words_cover_both_languages_and_procedure():
    for w in ["the", "का", "में", "सभापति", "महोदय", "sir", "hon"]:
        assert w in STOP_WORDS
    for w in ["किसान", "farmers", "railway", "रेलवे"]:
        assert w not in STOP_WORDS


def test_split_passages():
    assert split_passages(1, "Sir, I introduce the Bill.") == []  # too short
    assert split_passages(2, "Sir, I beg to move " + "that the Bill be taken into consideration " * 8) == []
    mid = split_passages(3, " ".join(f"w{i}" for i in range(450)))
    assert len(mid) == 3 and all(140 <= p.words <= 160 for p in mid)
    huge = split_passages(4, " ".join(f"w{i}" for i in range(15000)))
    assert len(huge) == 12  # capped...
    assert huge[0].text.startswith("w0 ") and int(huge[-1].text.split()[0][1:]) > 12000  # ...but spread out


def test_speech_topic_is_majority_by_words():
    from src.nlp.topics import speech_topics

    passages = [{"speech_id": 1, "words": 150}, {"speech_id": 1, "words": 150}, {"speech_id": 1, "words": 40},
                {"speech_id": 2, "words": 100}]
    assert speech_topics(passages, [3, -1, 5, -1]) == {1: 3, 2: -1}


THEMES = {
    "farm": ["farmers income MSP crop insurance irrigation fertiliser", "किसानों की आय फसल बीमा सिंचाई खाद मंडी"],
    "rail": ["railway station train coaches track electrification", "रेलवे स्टेशन ट्रेन डिब्बे पटरी विद्युतीकरण"],
    "health": ["hospital doctors AIIMS medical colleges vaccine", "अस्पताल डॉक्टर एम्स मेडिकल कॉलेज टीका"],
}


def test_topic_model_groups_hindi_and_english_together():
    pytest.importorskip("bertopic")
    from src.nlp.topics import bilingual_words, make_topic_model

    rng = np.random.default_rng(0)
    centres = {k: rng.normal(size=32) for k in THEMES}
    docs, vecs, truth = [], [], []
    for k, (en, hi) in THEMES.items():
        for i in range(120):
            words = (en if i % 2 else hi).split()
            docs.append(" ".join(rng.choice(words, size=12)))
            vecs.append(centres[k] + rng.normal(scale=0.15, size=32))  # stand-in for a multilingual encoder
            truth.append(k)
    model = make_topic_model(len(docs))
    topics, _ = model.fit_transform(docs, np.array(vecs))
    # Each theme is one topic, and that topic holds both its Hindi and English passages.
    for k in THEMES:
        found = {t for t, g in zip(topics, truth) if g == k and t != -1}
        assert len(found) == 1, (k, found)
        words = bilingual_words(model.get_topic(found.pop()))
        assert any(re.search(r"[ऀ-ॿ]", w) for w in words) and any(w.isascii() for w in words)


def test_bilingual_words():
    from src.nlp.topics import bilingual_words

    pairs = [(w, 1 / (i + 1)) for i, w in enumerate(["farmers", "msp", "crop", "income", "किसानों", "फसल"])]
    assert bilingual_words(pairs, n_each=2) == ["farmers", "msp", "किसानों", "फसल"]


def test_repair_devanagari_fixes_only_misplaced_signs():
    from src.nlp.textproc import repair_devanagari

    assert repair_devanagari("लेिकन") == "लेकिन"
    assert repair_devanagari("ये या िदखाना चाहते") == "ये या दिखाना चाहते"
    assert repair_devanagari("अिभभाषण") == "अभिभाषण"
    assert repair_devanagari("हम चाहते है ंकि") == "हम चाहते हैं कि"
    correct = "आवंटित करने से मिलेगी, किताब, महामहिम राष्ट्रपति, स्थिति"
    assert repair_devanagari(correct) == correct  # valid text is never touched


def test_quality_flags_ocr_junk_and_garbled_hindi():
    from src.nlp.textproc import usable

    assert usable("सभापति महोदय, हम चाहते हैं कि जिस तरह से बिहार में शराब बंदी लागू की गई है")
    assert usable("Sir, where is the Minister? What is this? You cannot start like this.")
    assert not usable("क Used । Ss iS 9S Jae जर Ube 0 «ils GI cose उ । ES GA GS CsI! Om नाक डि")
    assert not usable("ैं नीं द्विक मंी ेलिकन िदया ंको ान तिक दशे " * 3)
    # valid-looking word starts but lost conjuncts ("मंी" for मंत्री, "धानमंी" for प्रधानमंत्री)
    assert not usable("माननीय धानमंी जी और मंी जी ने कहा है कि इस वष हमार दशे म काय होगा, मंी जी ने "
                      "बताया कि सरकार की योजनाओं से लोगों को लाभ मिला है और यह काय जारी रहेगा मंी जी")


def test_debate_level_garble_and_language():
    from src.nlp.textproc import invalid_share, mostly_hindi

    clean = ["सभापति महोदय, किसानों की आय दोगुनी करने के लिए सरकार ने कई कदम उठाए हैं"] * 40
    garbled = clean[:30] + ["इस वष मंी जी ने धानमंी के साथ दशे के विकास पर काय किया"] * 10
    assert invalid_share(clean) == 0.0
    assert invalid_share(garbled) > 0.01
    assert invalid_share(["छोटा पाठ"]) == 0.0  # too little Hindi to judge
    assert mostly_hindi("सभापति महोदय, budget") and not mostly_hindi("Sir, the budget for किसान")
