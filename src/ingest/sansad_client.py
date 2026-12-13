"""Thin client for the Sansad eLibrary (DSpace 7) REST API.

Endpoints used:
  GET /discover/search/objects        faceted search, paginated
  GET /core/items/{uuid}/bundles      file bundles of an item (ORIGINAL = the PDF)
  GET {bitstream content link}        the file itself
"""
from __future__ import annotations

import logging
import time
from typing import Iterator

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from src import config

log = logging.getLogger(__name__)


class SansadClient:
    def __init__(
        self,
        base_url: str = config.API_BASE,
        delay: float = config.REQUEST_DELAY,
        session: requests.Session | None = None,
    ):
        self.base_url = base_url.rstrip("/")
        self.delay = delay
        self._last_call = 0.0
        self.session = session or self._make_session()

    @staticmethod
    def _make_session() -> requests.Session:
        s = requests.Session()
        retry = Retry(
            total=5,
            backoff_factor=2,  # 2s, 4s, 8s, ...
            status_forcelist=(429, 500, 502, 503, 504),
            allowed_methods=("GET",),
        )
        s.mount("https://", HTTPAdapter(max_retries=retry))
        s.headers.update(
            {
                "Accept": "application/json",
                "User-Agent": "parliament-speech-analyser/0.1 (student research project)",
            }
        )
        return s

    def _throttle(self) -> None:
        wait = self.delay - (time.monotonic() - self._last_call)
        if wait > 0:
            time.sleep(wait)
        self._last_call = time.monotonic()

    def get_json(self, url: str, params: dict | None = None) -> dict:
        if not url.startswith("http"):
            url = f"{self.base_url}/{url.lstrip('/')}"
        self._throttle()
        resp = self.session.get(url, params=params, timeout=60)
        resp.raise_for_status()
        return resp.json()

    # ---------- search ----------

    @staticmethod
    def build_filters(
        category: str | None = None,
        lok_sabha: int | None = None,
        session_number: str | None = None,
        debate_type: str | None = None,
    ) -> dict:
        """DSpace facet filters use the form f.<facet>=<value>,equals."""
        filters = {}
        if category:
            filters["f.category"] = f"{category},equals"
        if lok_sabha is not None:
            filters["f.loksabhanumber"] = f"{lok_sabha:02d},equals"
        if session_number:
            filters["f.sessionnumber"] = f"{session_number},equals"
        if debate_type:
            filters["f.debateType"] = f"{debate_type},equals"
        return filters

    def search_page(self, page: int, size: int, filters: dict) -> dict:
        params = {
            "dsoType": "ITEM",
            "page": page,
            "size": size,
            "sort": "dc.date.issued,ASC",
            **filters,
        }
        return self.get_json("discover/search/objects", params)

    def iter_items(
        self, filters: dict, size: int = config.PAGE_SIZE, max_pages: int | None = None
    ) -> Iterator[dict]:
        """Yield raw item objects across all result pages."""
        page = 0
        while True:
            data = self.search_page(page, size, filters)
            result = data["_embedded"]["searchResult"]
            objects = result.get("_embedded", {}).get("objects", [])
            info = result["page"]
            if page == 0:
                log.info(
                    "%s items across %s pages", info.get("totalElements"), info.get("totalPages")
                )
            for obj in objects:
                yield obj["_embedded"]["indexableObject"]
            page += 1
            if page >= info.get("totalPages", 0) or not objects:
                break
            if max_pages is not None and page >= max_pages:
                break

    # ---------- files ----------

    def pdf_links(self, item_uuid: str) -> list[dict]:
        """Return [{'name', 'size', 'url'}] for every file in the item's ORIGINAL bundle."""
        bundles = self.get_json(f"core/items/{item_uuid}/bundles")
        files = []
        for bundle in bundles.get("_embedded", {}).get("bundles", []):
            if bundle.get("name") != "ORIGINAL":
                continue
            bs = self.get_json(bundle["_links"]["bitstreams"]["href"])
            for b in bs.get("_embedded", {}).get("bitstreams", []):
                files.append(
                    {
                        "name": b.get("name"),
                        "size": b.get("sizeBytes"),
                        "url": b["_links"]["content"]["href"],
                    }
                )
        return files

    def download(self, url: str, dest) -> int:
        self._throttle()
        with self.session.get(url, stream=True, timeout=120) as resp:
            resp.raise_for_status()
            n = 0
            tmp = dest.with_suffix(dest.suffix + ".part")
            with open(tmp, "wb") as fh:
                for chunk in resp.iter_content(chunk_size=1 << 16):
                    fh.write(chunk)
                    n += len(chunk)
            tmp.rename(dest)
        return n
