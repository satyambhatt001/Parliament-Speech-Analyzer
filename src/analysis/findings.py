"""Phase 4 findings: who talks about what, where and when.

    python -m src.analysis.findings

1. Applies readable names from data/manual/topic_names.csv to the topics table. Topic ids
   change whenever the model is refitted, so each row carries a few check words; a row
   whose words no longer match its topic is skipped with a warning instead of mislabelling.
2. Measures attention in words spoken (not speech counts), leaving out outliers and
   procedural topics (President's address, amendment wording, ...).
3. Writes CSVs and a plain-language summary to data/findings/.

"Lift" compares a group to everyone: lift 2.0 means the group spends twice the share of its
words on a topic that the House as a whole does. Small groups are skipped, because a few
speeches can produce huge lifts by chance.
"""
from __future__ import annotations

import argparse
import csv
import logging
from pathlib import Path

import pandas as pd
import psycopg

from src import config

log = logging.getLogger("findings")
NAMES = config.DATA_DIR / "manual" / "topic_names.csv"
OUT = config.DATA_DIR / "findings"
SCHEMA = Path(__file__).resolve().parents[2] / "sql" / "schema.sql"

WORDS_SQL = """
SELECT p.topic_id, p.words, s.member_id, m.party_short AS party, m.state, m.gender,
       EXTRACT(YEAR FROM d.debate_date)::int AS year
FROM passages p
JOIN speeches s USING (speech_id)
JOIN debates d USING (debate_id)
LEFT JOIN members m USING (member_id)
JOIN topics t ON t.topic_id = p.topic_id
WHERE p.topic_id <> -1 AND COALESCE(t.kind, 'policy') = 'policy'
"""


def apply_names(conn, path: Path = NAMES) -> int:
    with conn.cursor() as cur:
        cur.execute("SELECT topic_id, top_words FROM topics")
        words = {tid: set(w or []) for tid, w in cur.fetchall()}
        applied = 0
        with open(path, encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                tid = int(r["topic_id"])
                checks = [c.strip().lower() for c in r["check_words"].split("|") if c.strip()]
                have = {w.lower() for w in words.get(tid, set())}
                if tid not in words or not any(c in have or any(c in w for w in have) for c in checks):
                    log.warning("Topic %s no longer looks like %r (model refitted?); not renamed", tid, r["name"])
                    continue
                cur.execute("UPDATE topics SET name = %s, kind = %s WHERE topic_id = %s", (r["name"], r["kind"], tid))
                applied += 1
    conn.commit()
    return applied


def shares(df: pd.DataFrame, group: str, names: dict[int, str], min_words: int) -> pd.DataFrame:
    """Share of each group's words per topic, with lift against the whole House."""
    df = df.dropna(subset=[group])
    overall = df.groupby("topic_id")["words"].sum() / df["words"].sum()
    g = df.groupby([group, "topic_id"]).agg(words=("words", "sum"), mps=("member_id", "nunique")).reset_index()
    totals = g.groupby(group)["words"].transform("sum")
    g["share"] = g["words"] / totals
    g["lift"] = g["share"] / g["topic_id"].map(overall)
    g["group_words"] = totals
    g["topic"] = g["topic_id"].map(names)
    return g[g["group_words"] >= min_words].sort_values([group, "lift"], ascending=[True, False])


def distinctive(g: pd.DataFrame, group: str, n: int = 3, min_share: float = 0.01,
                 min_mps: int = 3) -> dict[str, list]:
    """Top n topics by lift per group, among topics that are at least min_share of its words
    and that at least min_mps different MPs of the group spoke on. Without the MP rule, one
    prolific MP can make a whole party or state look obsessed with a niche topic."""
    out = {}
    keep = (g["share"] >= min_share) & (g["mps"] >= min_mps)
    for key, sub in g[keep].groupby(group):
        out[key] = [(r.topic, round(r.lift, 1), round(100 * r.share, 1)) for r in sub.nlargest(n, "lift").itertuples()]
    return out


def trends(df: pd.DataFrame, names: dict[int, str], first: int, last: int) -> pd.DataFrame:
    y = df.groupby(["year", "topic_id"])["words"].sum().reset_index()
    y["share"] = y["words"] / y.groupby("year")["words"].transform("sum")
    wide = y.pivot(index="topic_id", columns="year", values="share").fillna(0)
    wide["change"] = wide.get(last, 0) - wide.get(first, 0)
    wide["topic"] = wide.index.map(names)
    return wide.sort_values("change")


def run(dsn: str = config.DATABASE_URL, parties: int = 8, min_words: int = 50_000) -> Path:
    with psycopg.connect(dsn) as conn:
        conn.execute(SCHEMA.read_text())
        applied = apply_names(conn)
        names = dict(conn.execute("SELECT topic_id, COALESCE(name, label) FROM topics").fetchall())
        df = pd.DataFrame(conn.execute(WORDS_SQL).fetchall(),
                          columns=["topic_id", "words", "member_id", "party", "state", "gender", "year"])
        outlier_share = conn.execute(
            "SELECT COALESCE(AVG((topic_id = -1)::int), 0) FROM passages").fetchone()[0]
    log.info("Named %d topics; %s words of policy talk across %d passages", applied, f"{df.words.sum():,}", len(df))

    OUT.mkdir(parents=True, exist_ok=True)
    top_parties = df.groupby("party")["words"].sum().nlargest(parties).index
    party = shares(df[df["party"].isin(top_parties)], "party", names, min_words=min_words)
    state = shares(df, "state", names, min_words=min_words)
    gender = shares(df, "gender", names, min_words=min_words)
    # Full calendar years only: the 17th Lok Sabha ran from June 2019 to February 2024.
    years = sorted(y for y in df["year"].unique() if 2019 <= y <= 2023)
    trend = trends(df[df["year"].isin(years)], names, years[0], years[-1]) if len(years) >= 2 else pd.DataFrame()

    party.to_csv(OUT / "party_topics.csv", index=False)
    state.to_csv(OUT / "state_topics.csv", index=False)
    gender.to_csv(OUT / "gender_topics.csv", index=False)
    if not trend.empty:
        trend.to_csv(OUT / "topic_trends.csv")

    lines = ["# Findings: 17th Lok Sabha (2019-2024)", "",
             f"Based on {df.words.sum():,} words of policy debate in {len(df):,} passages "
             "(outliers and procedural topics left out). Lift = a group's share of words on a topic "
             "divided by the whole House's share. A topic is only reported for a group when at least "
             "3 of the group's MPs spoke on it.", ""]
    lines += ["## What each party talks about more than others", ""]
    for p, items in distinctive(party, "party").items():
        lines.append(f"- **{p}**: " + "; ".join(f"{t} ({l}x, {s}% of its words)" for t, l, s in items))
    if not trend.empty:
        lines += ["", f"## Biggest shifts in attention, {years[0]} to {years[-1]}", ""]
        for r in list(trend[trend["change"] > 0].tail(5).itertuples())[::-1]:
            lines.append(f"- up: **{r.topic}** ({100 * r.change:+.1f} points of all words)")
        for r in trend[trend["change"] < 0].head(5).itertuples():
            lines.append(f"- down: **{r.topic}** ({100 * r.change:+.1f} points)")
    lines += ["", "## The topic each state's MPs stand out on", ""]
    for s, items in sorted(distinctive(state, "state", n=1, min_share=0.02).items(), key=lambda kv: -kv[1][0][1]):
        t, l, sh = items[0]
        lines.append(f"- **{s}**: {t} ({l}x)")
    lines += ["", "## Women and men MPs", ""]
    for gname, items in distinctive(gender, "gender", n=4).items():
        lines.append(f"- **{gname}**: " + "; ".join(f"{t} ({l}x)" for t, l, _ in items))
    lines += ["", "Caveats: party and state are as of each MP's latest term; Hindi passages from debates "
              f"with garbled text are excluded; {100 * float(outlier_share):.0f}% of passages fit no topic "
              "clearly and are not counted."]
    (OUT / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    log.info("Wrote %s", OUT)
    return OUT / "summary.md"


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dsn", default=config.DATABASE_URL)
    ap.add_argument("--min-words", type=int, default=50_000,
                    help="smallest group (party/state) to report, in words of policy talk")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    print(run(args.dsn, min_words=args.min_words).read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
