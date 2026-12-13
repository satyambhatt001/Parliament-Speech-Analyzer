import pytest

from src.ingest.fetch_members import clean_member, parse_terms
from src.ingest.match import MemberMatcher, initials_compatible, make_key, name_variants

# Name formats as they appear in sansad.in/api_ls/member
DIRECTORY = [
    {"mpsno": 1, "name": "Dr. S Jagathratchakan"},
    {"mpsno": 2, "name": "Raja A"},
    {"mpsno": 3, "name": "Umesh G. Jadhav"},
    {"mpsno": 4, "name": "K. Jayakumar"},
    {"mpsno": 5, "name": "Sanjay Jaiswal"},
    {"mpsno": 6, "name": "Sanjay Haribhau Jadhav"},
    {"mpsno": 7, "name": "Ajay Misra"},
    {"mpsno": 8, "name": "Thamizhachi Thangapandian"},
    {"mpsno": 9, "name": "Supriya Sadanand Sule"},
    {"mpsno": 10, "name": "Pushpendra Singh Chandel"},
    {"mpsno": 11, "name": "Adhir Ranjan Chowdhury"},
]


@pytest.fixture(scope="module")
def matcher():
    return MemberMatcher(DIRECTORY, aliases={"Om Birla": 99})


@pytest.mark.parametrize(
    "debate_name,mpsno,method",
    [
        ("Pushpendra Singh Chandel", 10, "exact"),
        ("A. Raja", 2, "exact"),                       # initial moved to the front
        ("S. Jagathratchakan", 1, "exact"),            # title dropped
        ("Umesh Jadhav", 3, "no_initials"),            # middle initial missing
        ("Ajay Misra (TENI)", 7, "exact"),             # bracketed nickname
        ("T. Sumathy (A) Thamizhachi Thangapandian", 8, "exact"),  # alias form
        ("Supriya Sule", 9, "subset"),                 # middle name missing
        ("Adhir Ranjan Chaudhary", 11, "fuzzy"),       # spelling variant
        ("Om Birla", 99, "alias"),
    ],
)
def test_matches(matcher, debate_name, mpsno, method):
    m = matcher.match(debate_name)
    assert (m.mpsno, m.method) == (mpsno, method)


def test_conflicting_initials_do_not_match(matcher):
    assert matcher.match("J. Jayakumar").mpsno is None


def test_ambiguous_name_is_left_unmatched(matcher):
    # Two Sanjays named Jadhav/Jaiswal: "Sanjay" alone must not be guessed.
    assert matcher.match("Sanjay").mpsno is None


def test_unrelated_name_unmatched_with_guess(matcher):
    m = matcher.match("Nirmala Sitharaman")  # Rajya Sabha minister: not in the Lok Sabha list
    assert m.mpsno is None


def test_helpers():
    assert make_key("Dr. S Jagathratchakan").words == {"jagathratchakan"}
    assert initials_compatible(make_key("Umesh G. Jadhav"), make_key("Umesh Gopal Jadhav"))
    assert not initials_compatible(make_key("K. Jayakumar"), make_key("J. Jayakumar"))
    assert "Ajay Misra" in name_variants("Ajay Misra (TENI)")
    assert parse_terms("11,13,14,15,17,18") == [11, 13, 14, 15, 17, 18]


def test_clean_member_drops_contact_details():
    raw = {
        "mpsno": 344, "mpFirstLastName": "Raja A", "partySname": "DMK", "stateName": "Tamil Nadu",
        "constName": "Nilgiris", "lsExpr": "11,13,14,15,17,18", "categoryCode": " (SC) ",
        "email": "x@example.com", "personalPhone": "123", "presentFaddr": "somewhere",
    }
    c = clean_member(raw)
    assert c["reserved"] == "SC" and c["lok_sabhas"][-2:] == [17, 18]
    assert not {"email", "personalPhone", "presentFaddr"} & set(c)


def test_special_alias_codes():
    m = MemberMatcher(DIRECTORY, aliases={"Nirmala Sitharaman": "RS", "Secretary-General": "OFFICIAL",
                                          "Pramod Mahajan": "EXCLUDE"})
    assert m.match("Nirmala Sitharaman").method == "rajya_sabha"
    assert m.match("Secretary-General").method == "official"
    blocked = m.match("Pramod Mahajan")
    assert blocked.mpsno is None and blocked.method == "excluded"


def test_read_aliases(tmp_path):
    from src.db.link_members import read_aliases
    f = tmp_path / "a.csv"
    f.write_text("debate_name,mpsno,note\nSaugata Roy,2554,spelling\nPiyush Goyal,rs,\nBad,xyz,\n")
    assert read_aliases(f) == {"Saugata Roy": 2554, "Piyush Goyal": "RS"}
