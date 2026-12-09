"""
Convert source catalogs into search records, one JSON file per catalog
(<output-dir>/<catalog>.json). The API's search sync loads a file into the
keyword index whenever it changes.

BioModels conversion needs the Gene Ontology (go-basic.obo); it is downloaded
to --go-obo when that file is missing or older than --go-max-age-days.

Usage:
    python db_builder/build_search_records.py \
        --biomodels data/biomodels.json --go-obo data/go-basic.obo \
        --tooldb data/tooldb.json --tooldb-limit 300 \
        --output-dir data/search_records
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Callable, Optional

import requests

from search.ontologies import GeneOntology
from search.records import SearchRecord
from search.sources import biomodels, tooldb

GO_OBO_URL = "http://purl.obolibrary.org/obo/go/go-basic.obo"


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


def _replace_atomic(path: Path, write: Callable[[object], None], mode: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, mode, **({"encoding": "utf-8"} if "b" not in mode else {})) as stream:
            write(stream)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def _write_records(path: Path, records: list[SearchRecord]) -> None:
    payload = "[" + ",\n".join(r.model_dump_json() for r in records) + "]\n"
    _replace_atomic(path, lambda stream: stream.write(payload), "w")


def _download(url: str, path: Path) -> None:
    def write(stream) -> None:
        with requests.get(url, stream=True, timeout=120) as resp:
            resp.raise_for_status()
            for chunk in resp.iter_content(chunk_size=1 << 20):
                stream.write(chunk)

    _replace_atomic(path, write, "wb")


def load_gene_ontology(path: Path, url: str, max_age_days: float) -> GeneOntology:
    stale = not path.exists() or time.time() - path.stat().st_mtime > max_age_days * 86400
    if stale:
        try:
            _download(url, path)
            print(f"[search] downloaded {url} → {path}")
        except Exception as exc:  # noqa: BLE001
            if not path.exists():
                raise
            print(f"[search] GO download failed ({exc}); using cached {path}", file=sys.stderr)
    return GeneOntology.from_obo(path)


def _biomodels_raw(item: dict) -> dict:
    return item.get("raw_metadata") if isinstance(item.get("raw_metadata"), dict) else item


def main(argv: Optional[list[str]] = None) -> None:
    ap = argparse.ArgumentParser(description="Write per-catalog search-record files for the keyword index.")
    ap.add_argument("--biomodels", help="biomodels_fetch.py output (or raw BioModels model JSON array)")
    ap.add_argument("--go-obo", help="Gene Ontology OBO file; required with --biomodels")
    ap.add_argument("--go-obo-url", default=GO_OBO_URL)
    ap.add_argument("--go-max-age-days", type=float, default=30)
    ap.add_argument("--tooldb", help="ToolDB catalog JSON")
    ap.add_argument("--tooldb-limit", type=int, default=0, help="0 = all ToolDB records")
    ap.add_argument("--output-dir", required=True)
    args = ap.parse_args(argv)
    if args.biomodels and not args.go_obo:
        ap.error("--go-obo is required with --biomodels")

    out_dir = Path(args.output_dir)

    if args.biomodels and Path(args.biomodels).exists():
        go = load_gene_ontology(Path(args.go_obo), args.go_obo_url, args.go_max_age_days)
        raw = [_biomodels_raw(item) for item in _load_array(args.biomodels)]
        released = [m for m in raw if biomodels.is_released(m)]
        if len(released) < len(raw):
            print(f"[search] biomodels: skipped {len(raw) - len(released)} unreleased models")
        records = _convert("biomodels", released, lambda m: biomodels.to_search_record(m, go))
        _write_records(out_dir / "biomodels.json", records)
        print(f"[search] biomodels: wrote {len(records)} records → {out_dir / 'biomodels.json'}")
    elif args.biomodels:
        print(f"[search] biomodels: {args.biomodels} not found, leaving {out_dir / 'biomodels.json'} as is")

    if args.tooldb and Path(args.tooldb).exists():
        items = _load_array(args.tooldb)
        if args.tooldb_limit > 0:
            items = items[: args.tooldb_limit]
        records = _convert("tooldb", items, tooldb.to_search_record)
        _write_records(out_dir / "tooldb.json", records)
        print(f"[search] tooldb: wrote {len(records)} records → {out_dir / 'tooldb.json'}")
    elif args.tooldb:
        print(f"[search] tooldb: {args.tooldb} not found, leaving {out_dir / 'tooldb.json'} as is")


if __name__ == "__main__":
    main()
