import pandas as pd
import pytest

from src.analysis.findings import distinctive, shares, trends

NAMES = {0: "Railways", 1: "Farmers", 2: "Health"}


def frame(rows):
    df = pd.DataFrame(rows, columns=["topic_id", "words", "party", "year"])
    df["member_id"] = range(len(df))  # a different MP per row unless a test says otherwise
    return df


def test_lift_compares_group_share_to_whole_house():
    df = frame([(0, 600, "A", 2019), (1, 400, "A", 2019), (0, 200, "B", 2019), (1, 800, "B", 2019)])
    g = shares(df, "party", NAMES, min_words=0).set_index(["party", "topic_id"])
    # House: railways 800/2000 = 40%. Party A: 600/1000 = 60% -> lift 1.5
    assert g.loc[("A", 0), "share"] == pytest.approx(0.6)
    assert g.loc[("A", 0), "lift"] == pytest.approx(1.5)
    assert g.loc[("B", 1), "lift"] == pytest.approx(0.8 / 0.6)


def test_small_groups_are_dropped():
    df = frame([(0, 60_000, "Big", 2019), (1, 900, "Tiny", 2019)])
    assert set(shares(df, "party", NAMES, min_words=50_000)["party"]) == {"Big"}


def test_distinctive_ignores_topics_too_small_for_the_group():
    df = frame([(0, 980, "A", 2019), (2, 20, "A", 2019), (0, 500, "B", 2019), (1, 500, "B", 2019)])
    g = shares(df, "party", NAMES, min_words=0)
    # Health is A's highest-lift topic (A is its only speaker) but only 2% of A's words.
    assert distinctive(g, "party", n=1, min_share=0.05, min_mps=1)["A"][0][0] == "Railways"


def test_trends_measure_change_in_share():
    df = frame([(0, 500, "A", 2019), (1, 500, "A", 2019), (0, 200, "A", 2023), (1, 800, "A", 2023)])
    t = trends(df, NAMES, 2019, 2023).set_index("topic")
    assert t.loc["Farmers", "change"] == pytest.approx(0.3)
    assert t.loc["Railways", "change"] == pytest.approx(-0.3)


def test_topic_driven_by_one_mp_is_not_reported():
    rows = [(0, 300, "A", 2019), (0, 300, "A", 2019), (0, 300, "A", 2019), (1, 100, "A", 2019),
            (0, 500, "B", 2019), (1, 50, "B", 2019)]
    df = frame(rows)
    df.loc[3, "member_id"] = 99  # party A's farmers talk all comes from one MP
    g = shares(df, "party", NAMES, min_words=0)
    found = [t for t, _, _ in distinctive(g, "party", n=2, min_share=0.01)["A"]]
    assert "Farmers" not in found and "Railways" in found
