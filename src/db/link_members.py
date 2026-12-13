"""Phase 2, step 2: load the official directory and link debate names to it.

Example:
    python -m src.db.link_members            # 17th Lok Sabha
    python -m src.db.link_members --lok-sabha 16

Fills members.party / state / constituency / gender, records how each name was matched,
and writes data/reports/unmatched_members.csv for names that need a human look.
Fix those by adding rows to data/manual/member_aliases.csv (debate_name,mpsno) and re-running.
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
import logging
from pathlib import Path

import psycopg

from src import config
from src.ingest.match import NON_MEMBER_METHODS, SPECIAL_CODES, MemberMatcher

log = logging.getLogger("link_members")
SCHEMA = Path(__file__).resolve().parents[2] / "sql" / "schema.sql"
DIRECTORY = config.RAW_DIR / "ls_members.json"
ALIASES = config.DATA_DIR / "manual" / "member_aliases.csv"
REPORT = config.DATA_DIR / "reports" / "unmatched_members.csv"

UPSERT_MP = """
INSERT INTO mp_directory (mpsno, name, gender, party, party_short, state, constituency, reserved,
                          lok_sabhas, terms, status, qualification, profession)
VALUES (%(mpsno)s, %(name)s, %(gender)s, %(party)s, %(party_short)s, %(state)s, %(constituency)s,
        %(reserved)s, %(lok_sabhas)s, %(terms)s, %(status)s, %(qualification)s, %(profession)s)
ON CONFLICT (mpsno) DO UPDATE SET
    name = EXCLUDED.name, party = EXCLUDED.party, party_short = EXCLUDED.party_short,
    state = EXCLUDED.state, constituency = EXCLUDED.constituency, lok_sabhas = EXCLUDED.lok_sabhas,
    terms = EXCLUDED.terms, status = EXCLUDED.status
"""


def read_aliases(path: Path = ALIASES) -> dict[str, int | str]:
    """debate_name -> mpsno, or one of the codes RS / OFFICIAL / EXCLUDE."""
    if not path.exists():
        return {}
    out = {}
    with open(path, encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            name, value = (r.get("debate_name") or "").strip(), (r.get("mpsno") or "").strip()
            if not name or not value:
                continue
            if value.isdigit():
                out[name] = int(value)
            elif value.upper() in SPECIAL_CODES:
                out[name] = value.upper()
            else:
                log.warning("Ignoring alias %r: mpsno %r is not a number or RS/OFFICIAL/EXCLUDE", name, value)
    return out


def link(lok_sabha: int = 17, dsn: str = config.DATABASE_URL) -> dict:
    directory = json.loads(DIRECTORY.read_text(encoding="utf-8"))
    pool = [d for d in directory if lok_sabha in d["lok_sabhas"]]
    log.info("%d directory entries served in Lok Sabha %d", len(pool), lok_sabha)
    matcher = MemberMatcher(pool, read_aliases())
    by_id = {d["mpsno"]: d for d in directory}

    with psycopg.connect(dsn) as conn, conn.cursor() as cur:
        conn.execute(SCHEMA.read_text())
        cur.executemany(UPSERT_MP, directory)

        cur.execute(
            """SELECT m.member_id, m.name, COUNT(*) AS n
               FROM members m JOIN debate_members dm USING (member_id)
               JOIN debates d USING (debate_id)
               WHERE d.lok_sabha = %s GROUP BY 1, 2""",
            (lok_sabha,),
        )
        rows = cur.fetchall()

        stats = collections.Counter()
        appearances = collections.Counter()
        unmatched = []
        updates = []
        for member_id, name, n in rows:
            m = matcher.match(name)
            stats[m.method or "unmatched"] += 1
            if m.method in NON_MEMBER_METHODS:
                appearances["non_member"] += n
            else:
                appearances["matched" if m.mpsno else "unmatched"] += n
            if m.mpsno:
                d = by_id[m.mpsno]
                updates.append(
                    (m.mpsno, d["party"], d["party_short"], d["state"], d["constituency"],
                     d["gender"], m.method, m.score, member_id)
                )
            else:
                # Clear any earlier link, so fixing an alias or blocking a match takes effect.
                updates.append((None, None, None, None, None, None, m.method, m.score, member_id))
                if not m.method:
                    unmatched.append((name, n, m.best_guess or "", m.score))

        cur.executemany(
            """UPDATE members SET mpsno = %s, party = %s, party_short = %s, state = %s,
                   constituency = %s, gender = %s, match_method = %s, match_score = %s
               WHERE member_id = %s""",
            updates,
        )
        conn.commit()

    REPORT.parent.mkdir(parents=True, exist_ok=True)
    with open(REPORT, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["debate_name", "debates", "best_guess", "score"])
        w.writerows(sorted(unmatched, key=lambda r: -r[1]))

    total = sum(stats.values())
    log.info("Names: %d total, %s", total, dict(stats))
    members_total = appearances["matched"] + appearances["unmatched"]
    pct = 100 * appearances["matched"] / max(1, members_total)
    log.info(
        "%.1f%% of Lok Sabha MP appearances now have party and state "
        "(%d appearances by Rajya Sabha ministers and officials set aside)",
        pct, appearances["non_member"],
    )
    log.info("Unmatched names written to %s", REPORT)
    return {"stats": dict(stats), "appearance_pct": pct, "unmatched": len(unmatched)}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lok-sabha", type=int, default=17)
    ap.add_argument("--dsn", default=config.DATABASE_URL)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    link(args.lok_sabha, args.dsn)


if __name__ == "__main__":
    main()
