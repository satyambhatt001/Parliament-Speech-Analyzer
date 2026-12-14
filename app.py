"""Parliament Speech Analyser - dashboard.

    streamlit run app.py

Reads the Postgres database built by the pipeline (see README). Every number is measured
in words spoken, not speech counts, so a one-line interjection doesn't weigh as much as a
twenty-minute speech.
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import psycopg
import streamlit as st

from src import config

st.set_page_config(page_title="Parliament Speech Analyser", layout="wide")

# Colours (validated reference palette): one hue for magnitude, blue-grey-red for lift.
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
LIFT_SCALE = [(0.0, "#1757ac"), (0.25, "#84b9f3"), (0.5, "#efefef"), (0.75, "#f4a08f"), (1.0, "#c42f30")]
LANG_COLOURS = {"Hindi": BLUE, "English": ORANGE, "Mixed": AQUA}
MIN_MPS = int(os.getenv("DASHBOARD_MIN_MPS", "3"))  # MPs needed before a group-topic cell is shown
MIN_WORDS = int(os.getenv("DASHBOARD_MIN_WORDS", "50000"))  # smallest party/state to compare


def database_url() -> str:
    """Streamlit Cloud keeps the hosted database address in its secrets; locally it comes
    from .env / the DATABASE_URL environment variable via src.config."""
    try:
        if "DATABASE_URL" in st.secrets:
            return st.secrets["DATABASE_URL"]
    except Exception:  # no secrets file when running locally
        pass
    return config.DATABASE_URL


@st.cache_resource
def connection():
    return psycopg.connect(database_url(), autocommit=True)


@st.cache_data(ttl=3600)
def q(sql: str, params: tuple = ()) -> pd.DataFrame:
    for attempt in (1, 2):
        try:
            with connection().cursor() as cur:
                cur.execute(sql, params)
                cols = [c.name for c in cur.description]
                return pd.DataFrame(cur.fetchall(), columns=cols)
        except psycopg.OperationalError:
            # Hosted free databases suspend when idle and drop the connection: reconnect once.
            connection.clear()
            if attempt == 2:
                raise


def bar(df, x, y, title, colour=BLUE, hover=None, height=None, x_title=None):
    fig = px.bar(df, x=x, y=y, orientation="h", hover_data=hover, title=title,
                 height=height or max(260, 28 * len(df) + 90))
    fig.update_traces(marker_color=colour, marker_line_width=0)
    fig.update_layout(yaxis={"categoryorder": "total ascending", "title": None},
                      xaxis={"title": x_title or x, "gridcolor": "rgba(128,128,128,0.15)"},
                      margin=dict(l=10, r=10, t=50, b=10), bargap=0.25)
    return fig


def lift_table(group_col: str, min_words: int = MIN_WORDS) -> pd.DataFrame:
    """Share of a group's policy words on each topic vs the whole House's share."""
    df = q(f"""
        SELECT {group_col} AS grp, t.topic_id, COALESCE(t.name, t.label) AS topic,
               SUM(p.words) AS words, COUNT(DISTINCT s.member_id) AS mps
        FROM passages p JOIN speeches s USING (speech_id) JOIN members m USING (member_id)
        JOIN topics t ON t.topic_id = p.topic_id
        WHERE p.topic_id <> -1 AND COALESCE(t.kind, 'policy') = 'policy' AND {group_col} IS NOT NULL
        GROUP BY 1, 2, 3""")
    if df.empty:
        return df
    overall = df.groupby("topic_id")["words"].sum() / df["words"].sum()
    df["group_words"] = df.groupby("grp")["words"].transform("sum")
    df["share"] = df["words"] / df["group_words"]
    df["lift"] = df["share"] / df["topic_id"].map(overall)
    return df[df["group_words"] >= min_words]


# ------------------------------------------------------------------------- header
st.title("Parliament Speech Analyser")
st.caption("What the 17th Lok Sabha (2019-2024) talked about, in Hindi and English - "
           "from the Parliament Digital Library, matched to MPs and modelled with multilingual BERTopic.")

try:
    totals = q("""
        SELECT (SELECT COUNT(*) FROM debates WHERE lok_sabha = 17)            AS debates,
               (SELECT COUNT(DISTINCT debate_id) FROM speeches)                AS debates_with_text,
               (SELECT COUNT(*) FROM speeches WHERE role <> 'chair')           AS speeches,
               (SELECT COALESCE(SUM(word_count), 0) FROM speeches WHERE role <> 'chair') AS words,
               (SELECT COUNT(DISTINCT member_id) FROM speeches WHERE member_id IS NOT NULL) AS speakers,
               (SELECT COUNT(*) FROM topics WHERE topic_id <> -1)              AS topics""").iloc[0]
except Exception as e:  # database not running or not built yet
    st.error(f"Could not read the database ({e}). Start Postgres and run the pipeline first - see README.")
    st.stop()

c = st.columns(5)
c[0].metric("Debates indexed", f"{totals.debates:,}")
c[1].metric("Debates with full text", f"{totals.debates_with_text:,}")
c[2].metric("Speeches by MPs and ministers", f"{totals.speeches:,}")
c[3].metric("Words of speech", f"{totals.words / 1e6:.1f} M" if totals.words >= 1e6 else f"{totals.words:,}")
c[4].metric("Topics found", f"{totals.topics}")

tab_overview, tab_topics, tab_parties, tab_states, tab_mps = st.tabs(
    ["Overview", "Topics", "Parties", "States", "MPs"])

# ------------------------------------------------------------------------- overview
with tab_overview:
    left, right = st.columns(2)
    with left:
        top = q("""
            SELECT m.name AS mp, COALESCE(m.party_short, '-') AS party, COUNT(*) AS speeches,
                   SUM(s.word_count) AS words
            FROM speeches s JOIN members m USING (member_id)
            WHERE s.role <> 'chair' GROUP BY 1, 2 ORDER BY words DESC LIMIT 15""")
        top["label"] = top["mp"] + " (" + top["party"] + ")"
        top["words per speech"] = (top["words"] / top["speeches"]).round().astype(int)
        st.plotly_chart(bar(top, "words", "label", "Who spoke the most (words)",
                            hover=["speeches", "words per speech"], x_title="words"), width="stretch")
    with right:
        lang = q("""SELECT language, SUM(word_count) AS words FROM speeches
                    WHERE role <> 'chair' GROUP BY 1""")
        lang["language"] = lang["language"].map({"hi": "Hindi", "en": "English", "mixed": "Mixed"})
        lang["share"] = (100 * lang["words"] / lang["words"].sum()).round(1)
        fig = px.bar(lang.sort_values("words"), x="words", y="language", orientation="h",
                     color="language", color_discrete_map=LANG_COLOURS, hover_data=["share"],
                     title="Language of the speeches (words)", height=260)
        fig.update_layout(showlegend=False, yaxis_title=None, margin=dict(l=10, r=10, t=50, b=10))
        fig.update_traces(marker_line_width=0)
        st.plotly_chart(fig, width="stretch")
        st.caption("More than half of what MPs say is in Hindi - an English-only model would miss most "
                   "of the debate, which is why the topic model uses multilingual embeddings.")

        topics = q("""SELECT COALESCE(t.name, t.label) AS topic, SUM(p.words) AS words
                      FROM passages p JOIN topics t ON t.topic_id = p.topic_id
                      WHERE p.topic_id <> -1 AND COALESCE(t.kind, 'policy') = 'policy'
                      GROUP BY 1 ORDER BY 2 DESC LIMIT 12""")
        st.plotly_chart(bar(topics, "words", "topic", "Biggest topics (words)", x_title="words"),
                        width="stretch")

# ------------------------------------------------------------------------- topics
with tab_topics:
    tlist = q("""SELECT topic_id, COALESCE(name, label) AS topic, top_words, n_passages
                 FROM topics WHERE topic_id <> -1 AND COALESCE(kind, 'policy') = 'policy'
                 ORDER BY n_passages DESC""")
    choice = st.selectbox("Topic", tlist["topic"], index=0)
    row = tlist[tlist["topic"] == choice].iloc[0]
    tid = int(row.topic_id)
    st.markdown("**Top words:** " + " · ".join(row.top_words or []))

    left, right = st.columns(2)
    with left:
        yr = q("""SELECT EXTRACT(YEAR FROM d.debate_date)::int AS year,
                         SUM(p.words) FILTER (WHERE p.topic_id = %s) AS topic_words, SUM(p.words) AS all_words
                  FROM passages p JOIN speeches s USING (speech_id) JOIN debates d USING (debate_id)
                  WHERE p.topic_id <> -1 GROUP BY 1 ORDER BY 1""", (tid,))
        yr["share of all words (%)"] = (100 * yr["topic_words"].fillna(0) / yr["all_words"]).round(2)
        fig = px.bar(yr, x="year", y="share of all words (%)", title="Attention by year", height=300,
                     hover_data={"topic_words": ":,"})
        fig.update_traces(marker_color=BLUE, marker_line_width=0)
        fig.update_layout(xaxis={"dtick": 1}, margin=dict(l=10, r=10, t=50, b=10))
        st.plotly_chart(fig, width="stretch")
        st.caption("Reflects the legislative agenda: these are full debates on bills and the Budget, so a "
                   "year jumps when a bill on the topic came up. 2024 covers January-February only.")
    with right:
        mps = q("""SELECT m.name || ' (' || COALESCE(m.party_short, '-') || ')' AS mp, SUM(p.words) AS words
                   FROM passages p JOIN speeches s USING (speech_id) JOIN members m USING (member_id)
                   WHERE p.topic_id = %s GROUP BY 1 ORDER BY 2 DESC LIMIT 10""", (tid,))
        st.plotly_chart(bar(mps, "words", "mp", "MPs who spoke most on it", x_title="words"),
                        width="stretch")

    party = lift_table("m.party_short")
    p = party[(party["topic_id"] == tid) & (party["mps"] >= MIN_MPS)].sort_values("lift", ascending=False)
    if not p.empty:
        p["share of party's words (%)"] = (100 * p["share"]).round(2)
        p["lift"] = p["lift"].round(2)
        st.markdown("**Which parties raise it more than the House average** "
                    f"(parties with ≥{MIN_WORDS:,} words; ≥{MIN_MPS} of their MPs on the topic)")
        st.dataframe(p[["grp", "lift", "share of party's words (%)", "mps"]].rename(columns={"grp": "party"}),
                     hide_index=True, width="stretch")

    ex = q("""SELECT m.name AS mp, m.party_short AS party, d.debate_date AS date, d.title AS debate,
                     LEFT(s.text, 600) AS excerpt
              FROM speeches s JOIN members m USING (member_id) JOIN debates d USING (debate_id)
              WHERE s.topic_id = %s AND s.word_count BETWEEN 150 AND 2000
              ORDER BY s.word_count DESC LIMIT 3""", (tid,))
    if not ex.empty:
        st.markdown("**Example speeches**")
        for r in ex.itertuples():
            with st.expander(f"{r.mp} ({r.party or '-'}), {r.date}: {r.debate[:90]}"):
                st.write(r.excerpt + " …")

# ------------------------------------------------------------------------- parties
with tab_parties:
    party = lift_table("m.party_short")
    if party.empty:
        st.info(f"No party has {MIN_WORDS:,}+ words of topic-modelled policy debate yet.")
    else:
        biggest = party.groupby("grp")["group_words"].first().nlargest(8).index
        top_topics = party.groupby("topic")["words"].sum().nlargest(20).index
        grid = party[party["grp"].isin(biggest) & party["topic"].isin(top_topics)].copy()
        grid.loc[grid["mps"] < MIN_MPS, "lift"] = np.nan  # too few MPs to say
        mat = grid.pivot(index="topic", columns="grp", values="lift").reindex(index=top_topics, columns=biggest)
        log_lift = np.log2(mat.clip(lower=0.25, upper=4))
        fig = go.Figure(go.Heatmap(
            z=log_lift.values, x=list(mat.columns), y=list(mat.index), zmin=-2, zmax=2,
            colorscale=LIFT_SCALE, xgap=2, ygap=2,
            customdata=mat.round(2).values,
            hovertemplate="%{x} on %{y}<br>lift %{customdata}× the House average<extra></extra>",
            colorbar=dict(title="lift", tickvals=[-2, -1, 0, 1, 2], ticktext=["¼×", "½×", "1×", "2×", "4×"])))
        fig.update_layout(title="How much more (red) or less (blue) each party talks about a topic than the House",
                          height=700, margin=dict(l=10, r=10, t=90, b=10), yaxis={"autorange": "reversed"},
                          xaxis={"side": "top"})
        st.plotly_chart(fig, width="stretch")
        st.caption(f"Lift = a party's share of its words on a topic ÷ the whole House's share. Blank cells: "
                   f"fewer than {MIN_MPS} of the party's MPs spoke on it. Large parties sit close to 1× by "
                   "construction - the BJP is more than half the House, so it largely *is* the average. "
                   "Party is as of each MP's latest term.")
        with st.expander("Table view"):
            st.dataframe(mat.round(2), width="stretch")

# ------------------------------------------------------------------------- states
with tab_states:
    state = lift_table("m.state")
    if state.empty:
        st.info(f"No state has {MIN_WORDS:,}+ words of topic-modelled policy debate yet.")
    else:
        names = sorted(state["grp"].unique())
        pick = st.selectbox("State", names, index=names.index("Punjab") if "Punjab" in names else 0)
        s = state[(state["grp"] == pick) & (state["mps"] >= MIN_MPS) & (state["share"] >= 0.01)]
        s = s.nlargest(10, "lift").assign(**{"share of state's words (%)": lambda d: (100 * d["share"]).round(2)})
        st.plotly_chart(bar(s, "lift", "topic", f"Topics {pick}'s MPs raise more than the House average",
                            colour=ORANGE, hover=["share of state's words (%)", "mps"], x_title="lift (× House average)"),
                        width="stretch")
        st.caption(f"Only topics at least {MIN_MPS} of the state's MPs spoke on and that are ≥1% of its words. "
                   f"States with under {MIN_WORDS:,} words of policy debate are not listed.")

# ------------------------------------------------------------------------- MPs
with tab_mps:
    roster = q("""SELECT m.member_id, m.name, m.party_short, m.state, m.constituency,
                         COUNT(*) AS speeches, SUM(s.word_count) AS words
                  FROM speeches s JOIN members m USING (member_id) WHERE s.role <> 'chair'
                  GROUP BY 1, 2, 3, 4, 5 HAVING SUM(s.word_count) >= 2000 ORDER BY words DESC""")
    label = roster["name"] + " (" + roster["party_short"].fillna("-") + ", " + roster["state"].fillna("-") + ")"
    pick = st.selectbox("MP", label, index=0)
    mp = roster[label == pick].iloc[0]
    c = st.columns(4)
    c[0].metric("Speeches", f"{mp.speeches:,}")
    c[1].metric("Words", f"{mp.words:,}")
    c[2].metric("Words per speech", f"{mp.words / mp.speeches:,.0f}")
    c[3].metric("Constituency", mp.constituency or "-")
    mt = q("""SELECT COALESCE(t.name, t.label) AS topic, SUM(p.words) AS words
              FROM passages p JOIN speeches s USING (speech_id) JOIN topics t ON t.topic_id = p.topic_id
              WHERE s.member_id = %s AND p.topic_id <> -1 AND COALESCE(t.kind, 'policy') = 'policy'
              GROUP BY 1 ORDER BY 2 DESC LIMIT 10""", (int(mp.member_id),))
    left, right = st.columns(2)
    with left:
        if mt.empty:
            st.info("No topic-modelled passages for this MP.")
        else:
            st.plotly_chart(bar(mt, "words", "topic", "What they talked about", x_title="words"),
                            width="stretch")
    with right:
        recent = q("""SELECT d.debate_date AS date, d.title AS debate, s.word_count AS words, s.language
                      FROM speeches s JOIN debates d USING (debate_id)
                      WHERE s.member_id = %s ORDER BY d.debate_date DESC, s.seq LIMIT 15""", (int(mp.member_id),))
        st.markdown("**Most recent speeches**")
        st.dataframe(recent, hide_index=True, width="stretch")

st.divider()
st.caption("Source: Parliament Digital Library (eparlib.sansad.in) and the sansad.in member directory. "
           "Text is OCR and contains errors; about 97% of speech words are matched to an MP. "
           "Code: github.com/satyambhatt001/Parliament-Speech-Analyzer")
