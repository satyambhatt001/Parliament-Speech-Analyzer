"""Step 2: download the debate PDFs listed in a metadata JSONL file.

Example:
    python -m src.ingest.download_pdfs data/raw/ls17_debates.jsonl --limit 50

Files land in data/pdfs/<uuid>.pdf. Existing files are skipped, so you can stop and resume.
A manifest (data/pdfs/manifest.jsonl) records what was fetched for the DB loader.
"""
from __future__ import annotations

import argparse
import json
import logging
from datetime import datetime, timezone

from src import config
from src.ingest.sansad_client import SansadClient

log = logging.getLogger("download_pdfs")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("jsonl")
    ap.add_argument("--limit", type=int, help="Stop after this many downloads")
    ap.add_argument("--max-mb", type=float, default=50, help="Skip files larger than this")
    args = ap.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    config.PDF_DIR.mkdir(parents=True, exist_ok=True)
    manifest = config.PDF_DIR / "manifest.jsonl"
    client = SansadClient()

    done = 0
    with open(args.jsonl, encoding="utf-8") as src, open(manifest, "a", encoding="utf-8") as man:
        for line in src:
            rec = json.loads(line)
            dest = config.PDF_DIR / f"{rec['uuid']}.pdf"
            if dest.exists():
                continue
            try:
                files = client.pdf_links(rec["uuid"])
            except Exception as e:  # keep going on a bad item
                log.warning("No file list for %s: %s", rec["uuid"], e)
                continue
            pdfs = [f for f in files if (f["name"] or "").lower().endswith(".pdf")] or files
            if not pdfs:
                log.info("No PDF for %s (%s)", rec["uuid"], rec["title"])
                continue
            f = pdfs[0]
            if f["size"] and f["size"] > args.max_mb * 1e6:
                log.info("Skipping %s: %.1f MB", rec["uuid"], f["size"] / 1e6)
                continue
            try:
                n = client.download(f["url"], dest)
            except Exception as e:
                log.warning("Download failed for %s: %s", rec["uuid"], e)
                continue
            man.write(
                json.dumps(
                    {
                        "uuid": rec["uuid"],
                        "file": dest.name,
                        "source_name": f["name"],
                        "bytes": n,
                        "downloaded_at": datetime.now(timezone.utc).isoformat(),
                    }
                )
                + "\n"
            )
            man.flush()
            done += 1
            log.info("[%d] %s  %s (%.0f KB)", done, rec["date"], rec["title"][:60], n / 1024)
            if args.limit and done >= args.limit:
                break
    log.info("Downloaded %d PDFs", done)


if __name__ == "__main__":
    main()
