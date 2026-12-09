"""
Fetch the ToolDB catalog: the NIAID Data Ecosystem's ComputationalTool records
(https://data.niaid.nih.gov, harvested from bio.tools), as a JSON array of
schema.org ComputationalTool records, the shape examples/tooldb_demo.json has.

Usage:
    python db_builder/tooldb_fetch.py --output data/tooldb.json
    python db_builder/tooldb_fetch.py --output data/tooldb.json --limit 300
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Optional

import requests
from requests.adapters import HTTPAdapter
from urllib3.util import Retry

NDE_API = (os.environ.get("NDE_API_URL") or "https://api.data.niaid.nih.gov/v1").rstrip("/")
QUERY = "@type:ComputationalTool"
# Everything the search records and the QV/KG builders read; records also carry large embedding vectors.
FIELDS = (
    "@type,identifier,name,description,url,applicationCategory,programmingLanguage,operatingSystem,"
    "keywords,topicCategory,featureList,input,output,mainEntityOfPage,codeRepository,softwareHelp,"
    "downloadUrl,citation,citedBy,license,isAccessibleForFree,author,softwareVersion,datePublished,"
    "dateModified,includedInDataCatalog"
)

_RETRY = Retry(total=5, backoff_factor=2, status_forcelist=(429, 500, 502, 503, 504))
SESSION = requests.Session()
SESSION.headers.update({"Accept": "application/json", "User-Agent": "CAIRNS-API/1.0"})
SESSION.mount("https://", HTTPAdapter(max_retries=_RETRY))
SESSION.mount("http://", HTTPAdapter(max_retries=_RETRY))


def _get(params: dict) -> dict:
    resp = SESSION.get(f"{NDE_API}/query", params=params, timeout=120)
    resp.raise_for_status()
    return resp.json()


def fetch_tools(limit: int = 0) -> list[dict]:
    """Every ComputationalTool record (or the first `limit`). Raises rather than return a partial catalog."""
    body = _get({"q": QUERY, "fetch_all": "true", "fields": FIELDS})
    total = int(body["total"])
    tools: dict[str, dict] = {}
    while True:
        hits = body.get("hits") or []
        for hit in hits:
            hit.pop("_score", None)
            hit.pop("_ignored", None)
            tools.setdefault(hit["_id"], hit)
        scroll_id = body.get("_scroll_id")
        if not hits or not scroll_id or (0 < limit <= len(tools)):
            break
        body = _get({"scroll_id": scroll_id})
        if body.get("success") is False:
            break
    if limit > 0:
        return list(tools.values())[:limit]
    if len(tools) != total:
        raise RuntimeError(f"NDE returned {len(tools)} of {total} ComputationalTool records")
    return list(tools.values())


def _write_atomic(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(records, stream, ensure_ascii=False)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def main(argv: Optional[list[str]] = None) -> None:
    ap = argparse.ArgumentParser(description="Fetch NDE ComputationalTool records → ToolDB JSON.")
    ap.add_argument("--output", default="data/tooldb.json")
    ap.add_argument("--limit", type=int, default=0, help="0 = all")
    args = ap.parse_args(argv)

    print(f"[tooldb] fetching ComputationalTool records from {NDE_API} (limit {args.limit or 'all'})…")
    try:
        tools = fetch_tools(args.limit)
    except Exception as exc:  # noqa: BLE001
        print(f"[tooldb] fetch failed: {exc}", file=sys.stderr)
        raise
    _write_atomic(Path(args.output), tools)
    print(f"[tooldb] wrote {len(tools)} records → {args.output}")


if __name__ == "__main__":
    main()
