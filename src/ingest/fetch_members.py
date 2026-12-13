"""Phase 2, step 1: download the official Lok Sabha member directory.

Source: https://sansad.in/api_ls/member, the public JSON behind sansad.in/ls/members.
It lists every Lok Sabha MP since 1952 with party, state, constituency and terms served.

Only public profile fields are kept. Phone numbers, email and addresses are dropped:
we don't need them, and a portfolio repo shouldn't carry them.

Example:
    python -m src.ingest.fetch_members
"""
from __future__ import annotations

import json
import logging
import re

from src import config
from src.ingest.sansad_client import SansadClient

log = logging.getLogger("fetch_members")
MEMBERS_URL = "https://sansad.in/api_ls/member"
OUT = config.RAW_DIR / "ls_members.json"


def parse_terms(expr) -> list[int]:
    """'11,13,14' -> [11, 13, 14]"""
    return sorted({int(t) for t in re.findall(r"\d+", str(expr or ""))})


def clean_member(m: dict) -> dict:
    reserved = (m.get("categoryCode") or "").strip().strip("()").strip() or None
    return {
        "mpsno": m["mpsno"],
        "name": (m.get("mpFirstLastName") or "").strip(),
        "name_last_first": (m.get("mpLastFirstName") or "").strip(),
        "first_name": (m.get("firstName") or "").strip(),
        "last_name": (m.get("lastName") or "").strip(),
        "gender": m.get("gender"),
        "party": m.get("partyFname"),
        "party_short": m.get("partySname"),
        "state": m.get("stateName"),
        "constituency": m.get("constName"),
        "reserved": reserved,  # SC / ST reserved constituency
        "lok_sabhas": parse_terms(m.get("lsExpr")),
        "terms": m.get("noOfTerms"),
        "status": m.get("status"),
        "qualification": m.get("qualification"),
        "profession": m.get("profession"),
        "updated_at": m.get("updatedAt"),
    }


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    client = SansadClient()
    data = client.get_json(MEMBERS_URL)
    raw = data.get("membersDtoList", [])
    members = [clean_member(m) for m in raw if m.get("mpsno")]
    config.RAW_DIR.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(members, ensure_ascii=False, indent=1), encoding="utf-8")
    ls17 = sum(1 for m in members if 17 in m["lok_sabhas"])
    log.info("Saved %d members (%d served in the 17th Lok Sabha) to %s", len(members), ls17, OUT)


if __name__ == "__main__":
    main()
