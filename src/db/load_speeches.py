"""Phase 3, step 2: split downloaded debate texts into speeches and load them.

Example:
    python -m src.db.load_speeches            # every text in data/text/
    python -m src.db.load_speeches --limit 20 # quick look

For each debate: clean the text, split it at speaker labels, work out which MP spoke
(matching against the debate's own member list first, then all linked MPs for ministers),
and replace that debate's rows in `speeches`. Re-running is safe.

Writes data/reports/unattributed_speakers.csv: the most common labels that could not be
tied to an MP, which is where to look for improvements.
"""
from __future__ import annotations

import argparse
import collections
import csv
import logging
from pathlib import Path

import psycopg

from src import config
from src.nlp.attribute import Candidate, attribute, skeleton
from src.nlp.segment import segment

log = logging.getLogger("load_speeches")
SCHEMA = Path(__file__).resolve().parents[2] / "sql" / "schema.sql"
TEXT_DIR = config.DATA_DIR / "text"
REPORT = config.DATA_DIR / "reports" / "unattributed_speakers.csv"

CANDIDATES_SQL = """
SELECT m.member_id, m.name, d.name, m.constituency
FROM members m LEFT JOIN mp_directory d USING (mpsno)
{where}
"""

INSERT = """
INSERT INTO speeches (debate_id, member_id, speaker_raw, seq, text, word_count, role, name_raw,
                      constituency_raw, language, laid_on_table, translated, time_marker, chair,
                      interruptions, match_method, match_score)
VALUES (%(debate_id)s, %(member_id)s, %(speaker_raw)s, %(seq)s, %(text)s, %(word_count)s, %(role)s,
        %(name)s, %(constituency)s, %(language)s, %(laid_on_table)s, %(translated)s, %(time_marker)s,
        %(chair)s, %(interruptions)s, %(match_method)s, %(match_score)s)
"""


def _candidates(rows) -> list[Candidate]:
    out = {}
    for member_id, name, official, constituency in rows:
        c = out.setdefault(member_id, Candidate(member_id, [], constituency))
        c.names += [n for n in (name, official) if n and n not in c.names]
    return list(out.values())


def _everyone(cur) -> list[Candidate]:
    """One candidate per real MP. The members table can hold the same MP under several
    spellings ("Saugata Roy", "Sougata Ray"); as separate candidates they would tie and
    nobody would be picked. Keep the row with the most debates and merge the names."""
    cur.execute(
        """SELECT m.member_id, m.name, d.name, m.constituency, COALESCE(m.mpsno, -m.member_id) AS person,
                  (SELECT COUNT(*) FROM debate_members dm WHERE dm.member_id = m.member_id) AS n
           FROM members m LEFT JOIN mp_directory d USING (mpsno)
           WHERE m.mpsno IS NOT NULL OR m.match_method = 'rajya_sabha'
           ORDER BY person, n DESC"""
    )
    people: dict[int, Candidate] = {}
    for member_id, name, official, constituency, person, _ in cur.fetchall():
        c = people.setdefault(person, Candidate(member_id, [], constituency))
        c.names += [n for n in (name, official) if n and n not in c.names]
    return list(people.values())


def _same_speaker(rows, skeleton_of) -> None:
    """A speaker's later turns often drop the constituency, or OCR garbles them. If an
    unplaced label matches a label already placed in the same debate, reuse that MP."""
    from src.nlp.attribute import _ratio

    placed = {}
    for r in rows:
        if r["member_id"] and r["name"]:
            placed.setdefault(skeleton_of(r["name"]), r["member_id"])
    for r in rows:
        if r["member_id"] or r["role"] == "chair" or not r["name"]:
            continue
        sk = skeleton_of(r["name"])
        hits = {mid for psk, mid in placed.items() if sk and _ratio(sk, psk) >= 88}
        if len(hits) == 1:
            r["member_id"], r["match_method"], r["match_score"] = hits.pop(), "same_speaker", 88.0


def load(dsn: str = config.DATABASE_URL, limit: int | None = None) -> dict:
    files = sorted(TEXT_DIR.glob("*.txt"))
    if limit:
        files = files[:limit]
    stats = collections.Counter()
    unattributed = collections.Counter()

    with psycopg.connect(dsn) as conn, conn.cursor() as cur:
        conn.execute(SCHEMA.read_text())
        cur.execute("SELECT debate_id::text FROM debates")
        known = {r[0] for r in cur.fetchall()}
        everyone = _everyone(cur)

        for i, path in enumerate(files, 1):
            debate_id = path.stem
            if debate_id not in known:
                continue
            speeches = segment(path.read_text(encoding="utf-8", errors="replace"))
            cur.execute(
                CANDIDATES_SQL.format(where="JOIN debate_members dm USING (member_id) WHERE dm.debate_id = %s"),
                (debate_id,),
            )
            local = _candidates(cur.fetchall())

            rows = []
            for s in speeches:
                a_id = a_method = a_score = None
                if s.role != "chair":
                    a = attribute(s.name, s.constituency, local)
                    if a.member_id is None and s.name:
                        # Ministers and late speakers may be missing from the item's list:
                        # try everyone, but demand a much clearer match.
                        g = attribute(s.name, s.constituency, everyone, threshold=90, margin=8)
                        if g.member_id is not None:
                            a, g.method = g, "global"
                    a_id, a_method, a_score = a.member_id, a.method, a.score
                rows.append({**s.as_dict(), "debate_id": debate_id, "member_id": a_id,
                             "match_method": a_method, "match_score": a_score})

            _same_speaker(rows, skeleton)
            for r in rows:
                if r["role"] == "chair":
                    stats["chair"] += 1
                    continue
                ok = bool(r["member_id"])
                stats["attributed" if ok else "unattributed"] += 1
                stats["words_attributed" if ok else "words_unattributed"] += r["word_count"]
                if not ok:
                    unattributed[r["speaker_raw"]] += 1

            cur.execute("DELETE FROM speeches WHERE debate_id = %s", (debate_id,))
            cur.executemany(INSERT, rows)
            stats["debates"] += 1
            stats["speeches"] += len(rows)
            if i % 50 == 0:
                conn.commit()
                log.info("%d/%d texts processed", i, len(files))
        conn.commit()

    REPORT.parent.mkdir(parents=True, exist_ok=True)
    with open(REPORT, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["speaker_label", "speeches"])
        w.writerows(unattributed.most_common())

    member_turns = stats["attributed"] + stats["unattributed"]
    words = stats["words_attributed"] + stats["words_unattributed"]
    log.info("%d debates, %d speeches (%d by the chair)", stats["debates"], stats["speeches"], stats["chair"])
    log.info(
        "Attributed to an MP: %.1f%% of member/minister speeches, %.1f%% of their words",
        100 * stats["attributed"] / max(1, member_turns), 100 * stats["words_attributed"] / max(1, words),
    )
    log.info("Unattributed labels written to %s", REPORT)
    return dict(stats)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dsn", default=config.DATABASE_URL)
    ap.add_argument("--limit", type=int)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    load(args.dsn, args.limit)


if __name__ == "__main__":
    main()
