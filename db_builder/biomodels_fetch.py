"""
Fetch models from the EBI BioModels repository (https://www.biomodels.org)
and normalise each one into the SAME
schema.org "ComputationalTool" record shape used by the existing ToolDB catalog.

Every record is tagged  source: "biomodels"  so the rest of the pipeline can
treat BioModels and ToolDB uniformly (one index, two sources).

Output: a JSON array of records, ready to be concatenated with the ToolDB JSON
and fed to tooldb_prepare_docs.py / build_kg_sqlite.py.

Usage:
    python db_builder/biomodels_fetch.py --output data/biomodels.json --limit 200
    python db_builder/biomodels_fetch.py --output data/biomodels.json --query "cancer" --limit 100

Network: talks to the public BioModels REST API over HTTPS (follows redirects).
No API key required.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import tempfile
import time
from pathlib import Path
from urllib.parse import quote

import requests
from requests.adapters import HTTPAdapter
from urllib3.util import Retry

# Base URL is env-overridable: the public site sits behind a CloudFront WAF that
# 403s some cloud egress IPs (e.g. AKS), so a mirror/proxy can be pointed at here.
BIOMODELS_BASE = (os.environ.get("BIOMODELS_BASE") or "https://www.biomodels.org").rstrip("/")
HEADERS = {"Accept": "application/json", "User-Agent": "CAIRNS-API/1.0"}

# BioModels answers slowly and intermittently; without retries one timeout aborts a full fetch.
_RETRY = Retry(total=5, backoff_factor=2, status_forcelist=(429, 500, 502, 503, 504))
SESSION = requests.Session()
SESSION.headers.update(HEADERS)
SESSION.mount("https://", HTTPAdapter(max_retries=_RETRY))
SESSION.mount("http://", HTTPAdapter(max_retries=_RETRY))
MAX_CONSECUTIVE_FAILURES = 10


def _clean_html(text: str) -> str:
    """BioModels descriptions embed SBML/XHTML notes — strip tags to plain text."""
    if not text:
        return ""
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def search_model_ids(query: str, limit: int) -> list[str]:
    """Return up to `limit` BioModels IDs matching a search query; limit <= 0 returns all of them."""
    ids: list[str] = []
    offset = 0
    page = 100 if limit <= 0 else min(limit, 100)
    while limit <= 0 or len(ids) < limit:
        url = (
            f"{BIOMODELS_BASE}/search?query={quote(query)}"
            f"&numResults={page}&offset={offset}&format=json"
        )
        resp = SESSION.get(url, timeout=60)
        resp.raise_for_status()
        data = resp.json()
        models = data.get("models", []) if isinstance(data, dict) else []
        if not models:
            break
        for m in models:
            mid = m.get("id") or m.get("submissionId")
            if mid:
                ids.append(str(mid))
        offset += page
        if len(models) < page:
            break
    return ids if limit <= 0 else ids[:limit]


def fetch_model(model_id: str) -> dict | None:
    """Fetch one model's metadata JSON; None if BioModels has no such model (404).

    Any other error is raised once the session's retries are exhausted.
    """
    url = f"{BIOMODELS_BASE}/{quote(model_id)}?format=json"
    resp = SESSION.get(url, timeout=60)
    if resp.status_code == 404:
        return None
    resp.raise_for_status()
    return resp.json()


def to_tool_record(model_id: str, model: dict) -> dict:
    """Map a BioModels model into the schema.org ComputationalTool shape.

    Only fields the downstream pipeline reads are populated; everything is
    tagged source=biomodels and given a stable biomodels_<id> tool id.
    """
    name = model.get("name") or model_id
    description = _clean_html(model.get("description", "")) or f"BioModels systems-biology model {model_id}."

    fmt = model.get("format", {})
    model_format = fmt.get("name") if isinstance(fmt, dict) else (fmt or "SBML")

    # Curation status / model type become keyword-like topics.
    keywords = []
    if model.get("curationStatus"):
        keywords.append(str(model["curationStatus"]))
    if model_format:
        keywords.append(str(model_format))
    for term in model.get("modellingApproach", []) or []:
        label = term.get("name") if isinstance(term, dict) else term
        if label:
            keywords.append(str(label))

    # topicCategory from any linked ontology terms (systems biology / disease).
    topics = []
    for term in (model.get("modelTags", []) or []) + (model.get("subjects", []) or []):
        label = term.get("name") if isinstance(term, dict) else term
        if label:
            topics.append({"name": str(label)})

    urls = [f"https://www.biomodels.org/{model_id}"]

    return {
        "@type": "ComputationalTool",
        "_id": f"biomodels_{model_id.lower()}",
        "identifier": model_id,
        "name": name,
        "description": description,
        # BioModels are model files, not runnable software; record the format as
        # the "language" so KG edges (USES_LANGUAGE) still carry useful signal.
        "programmingLanguage": [model_format] if model_format else [],
        "applicationCategory": ["Systems biology model"],
        "operatingSystem": [],
        "topicCategory": topics,
        "featureList": [],
        "keywords": keywords,
        "url": urls[0],
        "source": "biomodels",  # <-- the two-source tag
        # The complete, untouched metadata BioModels returned for this model —
        # nothing is dropped, even fields the mapping above doesn't use.
        "raw_metadata": model,
    }


def _write_atomic(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(records, stream, ensure_ascii=False, indent=2)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Fetch BioModels → ToolDB-compatible JSON.")
    ap.add_argument("--output", default="data/biomodels.json")
    ap.add_argument("--query", default="*", help="BioModels search query (default: all)")
    ap.add_argument("--limit", type=int, default=200, help="Max models to fetch; 0 = all")
    ap.add_argument("--sleep", type=float, default=0.1, help="Delay between model fetches (be polite)")
    args = ap.parse_args(argv)

    print(f"[biomodels] searching '{args.query}' (limit {args.limit})…")
    ids = search_model_ids(args.query, args.limit)
    print(f"[biomodels] {len(ids)} model ids found; fetching metadata…")

    records = []
    unreleased = missing = 0
    failures: list[str] = []
    consecutive_failures = 0
    for i, mid in enumerate(ids, 1):
        if i > 1:
            time.sleep(args.sleep)
        try:
            model = fetch_model(mid)
        except Exception as exc:  # noqa: BLE001
            failures.append(f"{mid}: {exc}")
            consecutive_failures += 1
            if consecutive_failures >= MAX_CONSECUTIVE_FAILURES:
                break
            continue
        consecutive_failures = 0
        if model is None:
            missing += 1
            continue
        # Assigned-but-unpublished ids return a stub without curationStatus.
        if not model.get("curationStatus"):
            unreleased += 1
            continue
        records.append(to_tool_record(mid, model))
        if i % 25 == 0:
            print(f"[biomodels] fetched {i}/{len(ids)}")

    out = Path(args.output)
    # Downstream this file replaces the whole BioModels catalog in the search
    # index, so a partial fetch must leave the previous file in place.
    if failures:
        if consecutive_failures >= MAX_CONSECUTIVE_FAILURES:
            print(f"[biomodels] BioModels looks unavailable: stopped after {consecutive_failures} failures "
                  f"in a row ({len(failures)} failed in all); leaving {out} as is:", file=sys.stderr)
        else:
            print(f"[biomodels] {len(failures)} of {len(ids)} models failed to fetch; leaving {out} as is:",
                  file=sys.stderr)
        for failure in failures[:5]:
            print(f"  ! {failure}", file=sys.stderr)
        raise SystemExit(1)
    _write_atomic(out, records)
    print(f"[biomodels] wrote {len(records)} records → {out} "
          f"(skipped {unreleased} unreleased, {missing} missing)")


if __name__ == "__main__":
    main()
