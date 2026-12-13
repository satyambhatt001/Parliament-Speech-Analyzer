"""Tests built from speaker labels and noise lines as they appear in the library's text
(labels quoted from the 2020-21 Budget discussion; speech bodies are placeholders)."""
from src.nlp.attribute import Candidate, attribute, skeleton
from src.nlp.segment import language_of, match_label, parse_label, segment

SAMPLE = """Title: General discussion on the Union Budget 2020-21 (Discussion not concluded).
14.06 hour
(Dr. (Prof.) Kirit P. Solanki in the Chair)
HON. CHAIRPERSON: Mahtab Ji, please begin.
SHRI BHARTRUHARI MAHTAB (CUTTACK): Sir, I rise to speak on the Budget. This year the fiscal
deficit target ...(Interruptions) has been revised.
2/398
7/9/22, 12:28 PM
The Finance Minister said: we will meet the target.
श्री रामप्रीत मंडल (झंझारपुर): सभापति महोदय, मैं बजट का समर्थन करता हूं।
...(व्यवधान)
14.23hrs
*श्रीमती शारदा अनिल पटेल (मेहसाणा;): महोदय, गुजरात के किसानों के लिए यह बजट अच्छा है।
#श्री मितेष पटेल (बका भाई) (आनंद): अध्यक्ष जी, धन्यवाद।
THE MINISTER OF STATE IN THE MINISTRY OF FINANCE AND MINISTER OF STATE IN THE MINISTRY OF CORPORATE AFFAIRS (SHRI ANURAG SINGH THAKUR): Sir, I will reply to the points raised.
संसदीय कार्य मंत्रालय में राज्य मंत्री तथा भारी उद्योग और लोक उद्यम मंत्रालय में राज्य मंत्री (श्री अर्जुन राम मेघवाल): सभापति जी, धन्यवाद।
SHRI S.C. UDASI (HAVERD): Sir, Karnataka needs more funds for irrigation.
PROF. (DR.) RAM SHANKAR (AGRA): Thank you, Sir.
माननीय सभापति : धन्यवाद।
ADV. DEAN KURIAKOSE: Sir, Kerala's demands are ignored.
"""


def by_label():
    return {s.speaker_raw: s for s in segment(SAMPLE)}


def test_turn_count_and_order():
    sp = segment(SAMPLE)
    assert [s.role for s in sp] == [
        "chair", "member", "member", "member", "member", "minister", "minister",
        "member", "member", "chair", "member",
    ]
    assert [s.seq for s in sp] == list(range(len(sp)))


def test_noise_removed_and_body_joined():
    mahtab = segment(SAMPLE)[1]
    assert mahtab.name == "BHARTRUHARI MAHTAB" and mahtab.constituency == "CUTTACK"
    assert "2/398" not in mahtab.text and "12:28 PM" not in mahtab.text
    assert "Interruptions" not in mahtab.text and mahtab.interruptions == 1
    # A body line containing a colon must not start a new speech.
    assert "The Finance Minister said: we will meet the target." in mahtab.text
    assert mahtab.time_marker == "14:06" and mahtab.chair == "Dr. (Prof.) Kirit P. Solanki"


def test_hindi_labels_and_markers():
    sp = segment(SAMPLE)
    mandal, sharda, mitesh = sp[2], sp[3], sp[4]
    assert (mandal.name, mandal.constituency, mandal.language) == ("रामप्रीत मंडल", "झंझारपुर", "hi")
    assert mandal.interruptions == 1
    assert sharda.constituency == "मेहसाणा" and sharda.laid_on_table and sharda.time_marker == "14:23"
    assert mitesh.constituency == "आनंद" and mitesh.translated and mitesh.name == "मितेष पटेल"


def test_minister_labels():
    sp = segment(SAMPLE)
    assert sp[5].name == "ANURAG SINGH THAKUR" and sp[5].role == "minister"
    assert sp[6].name == "अर्जुन राम मेघवाल" and sp[6].role == "minister"


def test_odd_labels():
    sp = segment(SAMPLE)
    assert (sp[7].name, sp[7].constituency) == ("S.C. UDASI", "HAVERD")
    assert (sp[8].name, sp[8].constituency) == ("RAM SHANKAR", "AGRA")
    assert (sp[10].name, sp[10].constituency) == ("DEAN KURIAKOSE", None)


def test_body_sentences_are_not_labels():
    assert match_label("Shri Modi said: this is a historic budget.") is None
    assert match_label("श्री मोदी जी ने इस सदन में कई बार कहा है कि किसानों की आय दोगुनी करनी है, उन्होंने कहा: हम करेंगे") is None


def test_language():
    assert language_of("Sir, I rise") == "en"
    assert language_of("सभापति महोदय") == "hi"
    assert language_of("Sir, सभापति महोदय, budget") == "mixed"


def test_skeleton_crosses_scripts():
    assert skeleton("झंझारपुर") == skeleton("Jhanjharpur")
    assert skeleton("केन्द्रपाड़ा") == skeleton("Kendrapara")
    assert skeleton("बहरामपुर") == skeleton("Baharampur")
    assert skeleton("अनुभव मोहंती") == skeleton("Anubhav Mohanty")


CANDIDATES = [
    Candidate(1, ["Bhartruhari Mahtab"], "Cuttack"),
    Candidate(2, ["Rampreet Mandal", "Ramprit Mandal"], "Jhanjharpur"),
    Candidate(3, ["Shardaben Anilbhai Patel", "Sharda Anilkumar Patel"], "Mahesana"),
    Candidate(4, ["Mitesh Rameshbhai Patel", "Miteshbhai Rameshbhai Patel"], "Anand"),
    Candidate(5, ["Anurag Singh Thakur"], "Hamirpur"),
    Candidate(6, ["Arjun Ram Meghwal"], "Bikaner"),
    Candidate(7, ["Shivkumar Chanabasappa Udasi"], "Haveri"),
    Candidate(8, ["Dean Kuriakose"], "Idukki"),
    Candidate(9, ["Ramesh Bidhuri"], "South Delhi"),
]


def test_attribution_end_to_end():
    want = {"BHARTRUHARI MAHTAB": 1, "रामप्रीत मंडल": 2, "शारदा अनिल पटेल": 3, "मितेष पटेल": 4,
            "ANURAG SINGH THAKUR": 5, "अर्जुन राम मेघवाल": 6, "S.C. UDASI": 7, "DEAN KURIAKOSE": 8}
    got = {}
    for s in segment(SAMPLE):
        if s.role != "chair" and s.name in want:
            got[s.name] = attribute(s.name, s.constituency, CANDIDATES).member_id
    assert got == want


def test_unknown_speaker_left_unattributed():
    a = attribute("RAM SHANKAR", "AGRA", CANDIDATES)  # not in this debate's member list
    assert a.member_id is None


# Layouts seen in real 17th Lok Sabha texts (bill introductions, 21 June 2019).
REAL_LAYOUT = """ 7/9/22,  3:49  PM
 Seventeenth  Loksabha
 >
 Title:  Introduction  of  the  Stray  Cows  (Protection  and  Control)  Board
 कुँवर  पुष्पेन्द्र  सिंह  चन्देल  (हमीरपुर)
 :
 महोदया,  मैं  प्रस्ताव  करता  हूं  कि  विधेयक  को  पुरःस्थापित  करने  की
 अनुमति दी  जाए  |
 HON.  CHAIRPERSON:  The  question  15:
 The  motion  was  adopted.
 कुवर  पुष्पेन्द्र  सिंह  चन्देल
 :
 महोदया,  मैं  विधेयक  को  पुर:स्थापित  करता  हूं
 16.  OOhrs
 1
 SHRI PARVESH SAHIB SINGH VERMA (WEST DELHD: Madam, I introduce the Bill.
 श्री  श्री  रंग  आपा  बारणे  (मावल;  : महोदया, मैं प्रस्ताव करता हूं।
"""


def test_real_layouts():
    sp = segment(REAL_LAYOUT)
    assert [s.role for s in sp] == ["member", "chair", "member", "member", "member"]
    first, _, second, verma, barne = sp
    assert (first.name, first.constituency) == ("पुष्पेन्द्र सिंह चन्देल", "हमीरपुर")
    assert "अनुमति दी जाए" in first.text and "Title" not in first.text
    assert second.name == "पुष्पेन्द्र सिंह चन्देल" and second.text.endswith("करता हूं")
    assert verma.constituency == "WEST DELHD" and verma.time_marker == "16:00"
    assert barne.constituency == "मावल" and barne.name.startswith("श्रीरंग")


def test_real_layout_attribution():
    cands = [Candidate(1, ["Pushpendra Singh Chandel", "Kunwar Pushpendra Singh Chandel"], "Hamirpur"),
             Candidate(2, ["Parvesh Sahib Singh Verma", "Parvesh Sahib Singh"], "West Delhi"),
             Candidate(3, ["Shrirang Appa Barne", "Shrirang Appa Chandu Barne"], "Maval")]
    got = [attribute(s.name, s.constituency, cands).member_id for s in segment(REAL_LAYOUT) if s.role != "chair"]
    assert got == [1, 1, 2, 3]


def test_only_listed_member_with_garbled_surname():
    cands = [Candidate(1, ["Janardan Singh Sigriwal"], "Maharajganj")]
    a = attribute("जनार्दन सिंह सीरियल", None, cands)
    assert a.member_id == 1 and a.method in ("name", "only_member")
    # ...but a different person is still rejected even when alone on the list
    assert attribute("SHASHI THAROOR", None, cands).member_id is None


def test_control_characters_removed():
    sp = segment("SHRI A RAJA (NILGIRIS): Sir,\x00 I rise\x07 to speak.")
    assert sp[0].text == "Sir, I rise to speak." and "\x00" not in sp[0].speaker_raw


def test_garbled_chair_labels():
    for label in ["माननीय सभापित", "माननीय अ", "माननीय अध्यM", "HON. CHAIRPERSON"]:
        assert parse_label(label)[0] == "chair", label
    assert parse_label("माननीय सदस्य श्री राम (आगरा)")[0] == "member"


def test_constituency_settles_name_lookalikes():
    cands = [Candidate(1, ["Kunwar Danish Ali"], "Amroha"), Candidate(2, ['Dinesh Lal "Nirahua" Yadav'], "Azamgarh")]
    assert attribute("दानिश अली", "अमरोहा", cands).member_id == 1


def test_split_words_and_single_names():
    cands = [Candidate(1, ["Satya Pal Singh"], "Baghpat"), Candidate(2, ["Sanjay Seth"], "Ranchi"),
             Candidate(3, ["Lavu Sri Krishna Devarayalu"], "Narasaraopet"),
             Candidate(4, ["Kanimozhi Rajathi Karunanidhi"], "Thoothukkudi"), Candidate(5, ["Vijay Kumar"], "Gaya")]
    assert attribute("सत्यपाल सिंह", None, cands).member_id == 1
    assert attribute("LAVU SRIKRISHNA DEVARAYALU", None, cands).member_id == 3
    assert attribute("KANIMOZHI", None, cands).member_id == 4


def test_same_speaker_reuses_match():
    from src.db.load_speeches import _same_speaker
    rows = [{"name": "SOUGATA RAY", "member_id": 7, "role": "member"},
            {"name": "SOUGATA RAY", "member_id": None, "role": "member", "match_method": None, "match_score": None},
            {"name": "SOMEONE ELSE", "member_id": None, "role": "member", "match_method": None, "match_score": None}]
    _same_speaker(rows, skeleton)
    assert [r["member_id"] for r in rows] == [7, 7, None]


# Layout of 2024-era texts (Motion of Thanks, June 2024): browser print footers,
# "*m102" turn markers and Hindi titles that lost their conjunct letters.
NEW_LAYOUT = """SHRIMATI POONAMBEN MAADAM (
JAMNAGAR): I extend my sincere thanks to the hon. President.
25/06/2024, 15:54 about:blank
about:blank 358/432
The country has seen transformation.
ी रामिशरोमिण वमा (ावी) : आज महामिहम रा पित जी के अिभभाषण पर
ीमती संगीता आजाद (लालगंज) : म सरकार की योजनाओ ंऔर महामिहम
*m102 SHRI RITESH PANDEY (AMBEDKAR NAGAR): This is my speech.
ी नरेन्द्र मोदी जी ने कहा: यह बात ठीक है
"""


def test_new_layout():
    sp = segment(NEW_LAYOUT)
    assert [s.constituency for s in sp] == ["JAMNAGAR", "ावी", "लालगंज", "AMBEDKAR NAGAR"]
    maadam, verma, azad, pandey = sp
    assert "about:blank" not in maadam.text and "transformation" in maadam.text
    assert maadam.name == "POONAMBEN MAADAM"
    assert verma.name == "रामिशरोमिण वमा" and azad.name == "संगीता आजाद"
    assert pandey.name == "RITESH PANDEY" and pandey.laid_on_table
    # a body line starting with a broken "ी" and no bracket stays inside the speech
    assert "मोदी जी ने कहा" in pandey.text


GARBLED_LAID = """श्री राजू बिष्ट (दार्जिलिंग): बजट पर मेरे विचार।
वहाँ  एक  महिला  बताती  है:
+t  सुनील  कुमार  सिंह  (चतरा):  मुझे  आम  बजट  2021-22  पर  हो  रही  चर्चा  में
«ft  अजय  टम्टा  (अलमोड़ा):  देश  के  यशस्वी  माननीय  प्रधानमंत्री
«Mf  ना रण भाई  काछडिय  (अमरेली):  मई  2019  में  हमारी  सरकार
-्रीमती  दर्शना  विक्रम  जरदोश  (सूरत):  वर्तमान  में
+श्री  अशोक  कुमार  रावत  (मिश्रित):  मैं  देश  के
संख्या  प्रतिवर्ष  बढ़ती  जा  रही  है  ।  अत:  मंत्रालय  को
"""


def test_garbled_laid_speech_labels():
    sp = segment(GARBLED_LAID)
    assert [s.constituency for s in sp] == ["दार्जिलिंग", "चतरा", "अलमोड़ा", "अमरेली", "सूरत", "मिश्रित"]
    assert [s.laid_on_table for s in sp] == [False, True, True, True, False, True]
    assert sp[1].name == "सुनील कुमार सिंह" and sp[4].name == "दर्शना विक्रम जरदोश"
    assert "महिला बताती है:" in sp[0].text and "अत: मंत्रालय" in sp[-1].text


def test_dr_without_full_stop():
    sp = segment("डा  श्रीकांत  एकनाथ  शिंदे  (कल्याण)  :  आज  केंद्रीय  बजट  पर")
    assert (sp[0].name, sp[0].constituency) == ("श्रीकांत एकनाथ शिंदे", "कल्याण")


def test_title_not_stripped_from_inside_names():
    assert segment("श्री श्रीकांत शिंदे (कल्याण): नमस्ते")[0].name == "श्रीकांत शिंदे"
    assert skeleton("श्रीकांत शिंदे") == skeleton("Shrikant Shinde")
    assert skeleton("श्री श्रीकांत शिंदे") == skeleton("Shrikant Shinde")
