"""Phase 3, step 1: download the full text of each debate.

Every item in the library has a TEXT bundle: the text DSpace extracted from the PDF.
It is ~200x smaller than the PDF (a Budget debate is 258 MB as PDF, 1.25 MB as text),
so we use it instead of downloading and parsing PDFs ourselves.

Two requests per debate (item with embedded bitstreams, then the text), throttled.
All 13,280 debates of the 17th Lok Sabha take several hours, so start with the
substantive debate types and grow from there:

    python -m src.ingest.fetch_texts data/raw/ls17_debates.jsonl --types bills --limit 20
    python -m src.ingest.fetch_texts data/raw/ls17_debates.jsonl --types bills
    python -m src.ingest.fetch_texts data/raw/ls17_debates.jsonl --types all

Re-running skips texts already downloaded.
"""
from __future__ import annotations

import argparse
import json
import logging
from datetime import datetime, timezone

from src import config
from src.ingest.sansad_client import SansadClient

log = logging.getLogger("fetch_texts")
TEXT_DIR = config.DATA_DIR / "text"
MANIFEST = TEXT_DIR / "manifest.jsonl"

# Groups of debate types (values of dc.type.debate).
TYPE_GROUPS = {
    # Full debates on legislation and policy: the richest material for NLP.
    "bills": {
        "GOVERNMENT BILLS", "BUDGET (GENERAL)", "BUDGET (RAILWAYS)",
        "MOTION OF THANKS ON THE PRESIDENT`S ADDRESS", "SHORT DURATION DISCUSSIONS (RULE-193)",
        "DISCUSSION UNDER RULE 193", "PRIVATE MEMBERS BILLS", "PRIVATE MEMBERS RESOLUTIONS",
        "STATUTORY RESOLUTIONS", "MOTION OF NO-CONFIDENCE", "DEMANDS FOR GRANTS",
        "SUPPLEMENTARY DEMANDS FOR GRANTS", "FINANCE BILL", "APPROPRIATION BILLS",
    },
    # Short constituency issues raised by individual MPs.
    "mentions": {"SPECIAL MENTION", "MATTERS UNDER RULE-377", "ZERO HOUR"},
    "statements": {"STATEMENT BY MINISTER", "STATEMENTS BY MINISTERS"},
}


def wanted(rec: dict, groups: list[str]) -> bool:
    if "all" in groups:
        return True
    dt = (rec.get("debate_type") or "").upper()
    return any(dt in TYPE_GROUPS[g] for g in groups)


def text_link(item: dict) -> dict | None:
    """Find the .txt bitstream in an item fetched with ?embed=bundles/bitstreams."""
    bundles = item.get("_embedded", {}).get("bundles", {}).get("_embedded", {}).get("bundles", [])
    for b in bundles:
        if b.get("name") != "TEXT":
            continue
        for bs in b.get("_embedded", {}).get("bitstreams", {}).get("_embedded", {}).get("bitstreams", []):
            return {"name": bs.get("name"), "size": bs.get("sizeBytes"), "url": bs["_links"]["content"]["href"]}
    return None


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("jsonl")
    ap.add_argument("--types", nargs="+", default=["bills"], choices=[*TYPE_GROUPS, "all"])
    ap.add_argument("--limit", type=int)
    ap.add_argument("--max-mb", type=float, default=20)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    TEXT_DIR.mkdir(parents=True, exist_ok=True)
    recs = [json.loads(l) for l in open(args.jsonl, encoding="utf-8") if l.strip()]
    todo = [r for r in recs if wanted(r, args.types) and not (TEXT_DIR / f"{r['uuid']}.txt").exists()]
    log.info("%d debates selected, %d still to download", sum(wanted(r, args.types) for r in recs), len(todo))
    if args.limit:
        todo = todo[: args.limit]

    client = SansadClient()
    done = missing = 0
    with open(MANIFEST, "a", encoding="utf-8") as man:
        for rec in todo:
            try:
                item = client.get_json(f"core/items/{rec['uuid']}", {"embed": "bundles/bitstreams"})
                link = text_link(item)
                if not link:
                    missing += 1
                    log.info("No text for %s (%s)", rec["date"], rec["title"][:60])
                    continue
                if link["size"] and link["size"] > args.max_mb * 1e6:
                    log.info("Skipping %s: text is %.1f MB", rec["uuid"], link["size"] / 1e6)
                    continue
                n = client.download(link["url"], TEXT_DIR / f"{rec['uuid']}.txt")
            except Exception as e:  # keep going; a re-run retries it
                log.warning("Failed %s: %s", rec["uuid"], e)
                continue
            man.write(json.dumps({"uuid": rec["uuid"], "source_name": link["name"], "bytes": n,
                                  "downloaded_at": datetime.now(timezone.utc).isoformat()}) + "\n")
            man.flush()
            done += 1
            if done % 25 == 0 or done <= 5:
                log.info("[%d/%d] %s  %s (%.0f KB)", done, len(todo), rec["date"], rec["title"][:50], n / 1024)
    log.info("Downloaded %d texts, %d items had no text", done, missing)


if __name__ == "__main__":
    main()
