"""Step 3: load metadata JSONL (and the PDF manifest, if present) into PostgreSQL.

Example:
    python -m src.db.load data/raw/ls17_debates.jsonl

Idempotent: re-running updates existing rows instead of duplicating them.
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import psycopg

from src import config
from src.ingest.parse import fallback_title

log = logging.getLogger("load")
SCHEMA = Path(__file__).resolve().parents[2] / "sql" / "schema.sql"

UPSERT_DEBATE = """
INSERT INTO debates (debate_id, handle, title, debate_date, lok_sabha, session, session_raw,
                     category, debate_type, question_type, ministry, language, source_uri, last_modified)
VALUES (%(uuid)s, %(handle)s, %(title)s, %(date)s, %(lok_sabha)s, %(session)s, %(session_raw)s,
        %(category)s, %(debate_type)s, %(question_type)s, %(ministry)s, %(language)s, %(uri)s,
        %(last_modified)s)
ON CONFLICT (debate_id) DO UPDATE SET
    title = EXCLUDED.title, debate_date = EXCLUDED.debate_date, debate_type = EXCLUDED.debate_type,
    session = EXCLUDED.session, last_modified = EXCLUDED.last_modified
"""


def _get_ids(cur, table: str, col: str, id_col: str, values: list[str]) -> dict[str, int]:
    if not values:
        return {}
    cur.executemany(
        f"INSERT INTO {table} ({col}) VALUES (%s) ON CONFLICT ({col}) DO NOTHING",
        [(v,) for v in values],
    )
    cur.execute(f"SELECT {col}, {id_col} FROM {table} WHERE {col} = ANY(%s)", (values,))
    return dict(cur.fetchall())


def load(jsonl: str, dsn: str = config.DATABASE_URL, batch: int = 500) -> int:
    with psycopg.connect(dsn) as conn:
        conn.execute(SCHEMA.read_text())
        n = 0
        with conn.cursor() as cur, open(jsonl, encoding="utf-8") as fh:
            for line in fh:
                rec = json.loads(line)
                rec["title"] = rec.get("title") or fallback_title(rec.get("debate_type"))
                cur.execute(UPSERT_DEBATE, rec)

                mids = _get_ids(cur, "members", "name", "member_id", rec["members"])
                cur.execute("DELETE FROM debate_members WHERE debate_id = %s", (rec["uuid"],))
                cur.executemany(
                    "INSERT INTO debate_members (debate_id, member_id, position) VALUES (%s, %s, %s)",
                    [(rec["uuid"], mids[m], i) for i, m in enumerate(rec["members"])],
                )

                kids = _get_ids(cur, "keywords", "term", "keyword_id", rec["keywords"])
                cur.execute("DELETE FROM debate_keywords WHERE debate_id = %s", (rec["uuid"],))
                cur.executemany(
                    "INSERT INTO debate_keywords (debate_id, keyword_id) VALUES (%s, %s)",
                    [(rec["uuid"], kids[k]) for k in rec["keywords"]],
                )
                n += 1
                if n % batch == 0:
                    conn.commit()
                    log.info("%d debates loaded", n)

            manifest = config.PDF_DIR / "manifest.jsonl"
            if manifest.exists():
                with open(manifest, encoding="utf-8") as mf:
                    rows = [json.loads(l) for l in mf if l.strip()]
                cur.executemany(
                    """INSERT INTO documents (debate_id, file_name, bytes, downloaded_at)
                       SELECT %(uuid)s, %(file)s, %(bytes)s, %(downloaded_at)s
                       WHERE EXISTS (SELECT 1 FROM debates WHERE debate_id = %(uuid)s)
                       ON CONFLICT (debate_id) DO NOTHING""",
                    rows,
                )
        conn.commit()
    log.info("Loaded %d debates", n)
    return n


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("jsonl")
    ap.add_argument("--dsn", default=config.DATABASE_URL)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    load(args.jsonl, args.dsn)


if __name__ == "__main__":
    main()
