"""
Convert source catalogs into search records, one JSON file per catalog
(<output-dir>/<catalog>.json). The API's search sync loads a file into the
keyword index whenever it changes.

Usage:
    python db_builder/build_search_records.py \
        --biomodels data/biomodels.json \
        --tooldb data/tooldb.json --tooldb-limit 300 \
        --output-dir data/search_records
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Callable, Optional

from search.records import SearchRecord
from search.sources import biomodels, tooldb


def _load_array(path: str) -> list[dict]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(data, dict):
        data = data.get("@graph", [data])
    return [item for item in data if isinstance(item, dict)]


def _convert(name: str, items: list[dict], convert: Callable[[dict], SearchRecord]) -> list[SearchRecord]:
    records: dict[str, SearchRecord] = {}
    failures: list[str] = []
    for item in items:
        try:
            record = convert(item)
        except Exception as exc:  # noqa: BLE001
            failures.append(f"{type(exc).__name__}: {exc}")
            continue
        records.setdefault(record.id, record)
    if failures:
        print(f"[search] {name}: skipped {len(failures)} records, e.g. {failures[0]}", file=sys.stderr)
    return list(records.values())


def _write_atomic(path: Path, records: list[SearchRecord]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = "[" + ",\n".join(r.model_dump_json() for r in records) + "]\n"
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.stem}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            stream.write(payload)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def _biomodels_raw(item: dict) -> dict:
    return item.get("raw_metadata") if isinstance(item.get("raw_metadata"), dict) else item


def main(argv: Optional[list[str]] = None) -> None:
    ap = argparse.ArgumentParser(description="Write per-catalog search-record files for the keyword index.")
    ap.add_argument("--biomodels", help="biomodels_fetch.py output (or raw BioModels model JSON array)")
    ap.add_argument("--tooldb", help="ToolDB catalog JSON")
    ap.add_argument("--tooldb-limit", type=int, default=0, help="0 = all ToolDB records")
    ap.add_argument("--output-dir", required=True)
    args = ap.parse_args(argv)

    out_dir = Path(args.output_dir)
    jobs = []
    if args.biomodels:
        jobs.append(("biomodels", args.biomodels, lambda item: biomodels.to_search_record(_biomodels_raw(item)), 0))
    if args.tooldb:
        jobs.append(("tooldb", args.tooldb, tooldb.to_search_record, args.tooldb_limit))

    for catalog, path, convert, limit in jobs:
        if not Path(path).exists():
            print(f"[search] {catalog}: {path} not found, leaving {out_dir / f'{catalog}.json'} as is")
            continue
        items = _load_array(path)
        if limit > 0:
            items = items[:limit]
        records = _convert(catalog, items, convert)
        _write_atomic(out_dir / f"{catalog}.json", records)
        print(f"[search] {catalog}: wrote {len(records)} records → {out_dir / f'{catalog}.json'}")


if __name__ == "__main__":
    main()
