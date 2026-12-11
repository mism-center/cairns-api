"""MDSC's search-record feed: GET <api>/search-records, a JSON array of SearchRecords for every public resource."""
from __future__ import annotations

from typing import Any, Optional

import requests

from search.records import SearchRecord
from search.sync import parse_records

CATALOG = "mdsc"


class MdscSource:
    catalog = CATALOG

    def __init__(self, api_url: str, timeout: float = 30):
        self.url = f"{api_url.rstrip('/')}/search-records"
        self.timeout = timeout
        self._etag: Optional[str] = None
        self._body: Optional[list[Any]] = None

    def signature(self) -> Optional[str]:
        """The feed's ETag, or None when it sends none. A 200 body is kept for the load() that follows."""
        self._body, self._etag = self._fetch(self._etag)
        return self._etag

    def load(self) -> list[SearchRecord]:
        body, self._body = self._body, None
        if body is None:
            body, _ = self._fetch(None)
        return parse_records(body, self.url)

    def _fetch(self, etag: Optional[str]) -> tuple[Optional[list[Any]], Optional[str]]:
        headers = {"Accept": "application/json"}
        if etag:
            headers["If-None-Match"] = etag
        resp = requests.get(self.url, headers=headers, timeout=self.timeout)
        if resp.status_code == 304 and etag:
            return None, etag
        if resp.status_code != 200:
            raise requests.HTTPError(f"GET {self.url}: HTTP {resp.status_code}", response=resp)
        body = resp.json()
        if not isinstance(body, list):
            raise ValueError(f"GET {self.url}: expected a JSON array, got {type(body).__name__}")
        return body, resp.headers.get("ETag")
