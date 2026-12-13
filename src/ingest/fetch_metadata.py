"""Step 1: pull debate metadata from the Sansad API into a JSONL file.

Example:
    python -m src.ingest.fetch_metadata --lok-sabha 17
    python -m src.ingest.fetch_metadata --lok-sabha 17 --max-pages 2   # quick test
    python -m src.ingest.fetch_metadata --lok-sabha 17 --questions     # Q&A instead

Re-running is safe: items already in the output file are skipped.
"""
from __future__ import annotations

import argparse
import json
import logging

from src import config
from src.ingest.parse import parse_item
from src.ingest.sansad_client import SansadClient

log = logging.getLogger("fetch_metadata")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--lok-sabha", type=int, default=17)
    ap.add_argument("--session", help="Roman numeral, e.g. III")
    ap.add_argument("--debate-type", help='e.g. "GOVERNMENT BILLS"')
    ap.add_argument("--questions", action="store_true", help="Fetch Part 1 (Q&A) instead of debates")
    ap.add_argument("--max-pages", type=int)
    ap.add_argument("--page-size", type=int, default=config.PAGE_SIZE)
    ap.add_argument("--out", help="Output JSONL path")
    args = ap.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    category = config.CATEGORY_QUESTIONS if args.questions else config.CATEGORY_DEBATES
    kind = "questions" if args.questions else "debates"
    config.RAW_DIR.mkdir(parents=True, exist_ok=True)
    out = args.out or config.RAW_DIR / f"ls{args.lok_sabha}_{kind}.jsonl"

    seen = set()
    try:
        with open(out, encoding="utf-8") as fh:
            seen = {json.loads(line)["uuid"] for line in fh if line.strip()}
        log.info("Resuming: %d items already in %s", len(seen), out)
    except FileNotFoundError:
        pass

    client = SansadClient()
    filters = client.build_filters(category, args.lok_sabha, args.session, args.debate_type)
    new = 0
    with open(out, "a", encoding="utf-8") as fh:
        for item in client.iter_items(filters, size=args.page_size, max_pages=args.max_pages):
            if item["uuid"] in seen:
                continue
            fh.write(json.dumps(parse_item(item), ensure_ascii=False) + "\n")
            seen.add(item["uuid"])
            new += 1
            if new % 500 == 0:
                log.info("%d new items written", new)
    log.info("Done: %d new items, %d total in %s", new, len(seen), out)


if __name__ == "__main__":
    main()
