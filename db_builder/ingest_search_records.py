"""
Load a JSON array of search records into the keyword-search index as the complete
set one catalog supplies. Records the catalog supplied before and omits now are removed.

Usage:
    python db_builder/ingest_search_records.py --catalog biomodels --input data/search_records/biomodels.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import config
from search.records import SearchRecord
from search.store import SearchStore


def main() -> None:
    ap = argparse.ArgumentParser(description="Replace one catalog's records in the keyword-search index.")
    ap.add_argument("--catalog", required=True, help="Catalog the records come from, e.g. biomodels")
    ap.add_argument("--input", required=True, help="JSON array of search records")
    ap.add_argument("--output", default=config.SEARCH_SQLITE_PATH, help="Search index SQLite path")
    args = ap.parse_args()

    data = json.loads(Path(args.input).read_text(encoding="utf-8"))
    records = [SearchRecord.model_validate(item) for item in data]
    stats = SearchStore(args.output).replace_catalog(args.catalog, records)
    print(
        f"[search] {args.catalog}: {stats['records']} records "
        f"({stats['changed']} changed, {stats['removed']} removed) → {args.output}"
    )


if __name__ == "__main__":
    main()
