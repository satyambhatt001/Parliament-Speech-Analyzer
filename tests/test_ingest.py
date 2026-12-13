import json
from pathlib import Path

import pytest

from src.ingest.parse import clean_name, fallback_title, parse_item, roman_to_int
from src.ingest.sansad_client import SansadClient

FIXTURE = json.loads((Path(__file__).parent / "fixtures" / "sample_search.json").read_text())
ITEMS = [o["_embedded"]["indexableObject"] for o in FIXTURE["_embedded"]["searchResult"]["_embedded"]["objects"]]


@pytest.mark.parametrize("s,n", [("I", 1), ("IV", 4), ("IX", 9), ("XIV", 14), ("XVIII", 18), ("3", 3), ("", None), ("XX-2009", None)])
def test_roman(s, n):
    assert roman_to_int(s) == n


def test_clean_name():
    assert clean_name("P.P. Chaudhary") == "P. P. Chaudhary"
    assert clean_name("  A. M.   Ariff ") == "A. M. Ariff"


def test_parse_budget_debate():
    r = parse_item(ITEMS[0])
    assert r["lok_sabha"] == 17
    assert r["session"] == 3
    assert r["date"] == "2020-02-10"
    assert r["debate_type"] == "BUDGET (GENERAL)"
    assert r["title"] == "General discussion on the Union Budget 2020-21 (Discussion not concluded)"
    assert "Supriya Sule" in r["members"] and len(r["members"]) == 6
    assert "Minimum Support Prices (MSP)" in r["keywords"]
    assert r["language"] == "Original"


def test_parse_missing_optional_fields():
    r = parse_item(ITEMS[1])
    assert r["lok_sabha"] == 15 and r["session"] == 5
    assert r["language"] is None and r["ministry"] is None


def test_filters():
    f = SansadClient.build_filters("Part 2(Other than Questions And Answers)", 17, "III")
    assert f["f.loksabhanumber"] == "17,equals"
    assert f["f.sessionnumber"] == "III,equals"


class FakeResp:
    def __init__(self, data):
        self._d = data

    def raise_for_status(self):
        pass

    def json(self):
        return self._d


class FakeSession:
    """Serves the fixture split into 2 pages of 1 item each."""

    def __init__(self):
        self.calls = []

    def get(self, url, params=None, timeout=None):
        self.calls.append(params)
        page = params["page"]
        objs = FIXTURE["_embedded"]["searchResult"]["_embedded"]["objects"][page:page + 1]
        return FakeResp({"_embedded": {"searchResult": {
            "_embedded": {"objects": objs},
            "page": {"number": page, "size": 1, "totalPages": 2, "totalElements": 2}}}})


def test_pagination():
    sess = FakeSession()
    client = SansadClient(delay=0, session=sess)
    got = list(client.iter_items({"f.loksabhanumber": "17,equals"}, size=1))
    assert [i["uuid"] for i in got] == [i["uuid"] for i in ITEMS]
    assert [c["page"] for c in sess.calls] == [0, 1]
    assert sess.calls[0]["dsoType"] == "ITEM"


def test_missing_title_falls_back_to_debate_type():
    item = json.loads(json.dumps(ITEMS[1]))
    del item["metadata"]["dc.title"]
    item["name"] = None
    assert parse_item(item)["title"] == "Short Duration Discussions (Rule-193)"
    assert fallback_title(None) == "Untitled"
