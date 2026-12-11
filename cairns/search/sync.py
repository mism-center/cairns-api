"""Keeps catalogs in the search index current from their sources, on one background thread.

This thread is the index's only writer while the API runs.
"""
from __future__ import annotations

import json
import logging
import threading
import time
from pathlib import Path
from typing import Callable, Optional, Protocol

from pydantic import ValidationError

from search.records import SearchRecord
from search.store import SearchStore

log = logging.getLogger(__name__)


class Source(Protocol):
    catalog: str

    def signature(self) -> Optional[str]:
        """Cheap identity of the current input; equal to the last ingested one means skip. None always loads."""

    def load(self) -> list[SearchRecord]: ...


class FileSource:
    """A JSON array of search records; the catalog is the file's stem."""

    def __init__(self, path: Path):
        self.path = path
        self.catalog = path.stem

    def signature(self) -> str:
        stat = self.path.stat()
        return f"{stat.st_mtime_ns}:{stat.st_size}"

    def load(self) -> list[SearchRecord]:
        return parse_records(json.loads(self.path.read_text(encoding="utf-8")), str(self.path))


def parse_records(items: list, origin: str) -> list[SearchRecord]:
    """The valid SearchRecords among items, skipping invalid ones with one warning."""
    records: list[SearchRecord] = []
    errors: list[ValidationError] = []
    for item in items:
        try:
            records.append(SearchRecord.model_validate(item))
        except ValidationError as exc:
            errors.append(exc)
    if items and not records:
        # Failing keeps the catalog's previous records; a schema mismatch must not empty it.
        raise ValueError(f"{origin}: none of its {len(items)} records is valid") from errors[0]
    if errors:
        log.warning("search sync: %s: skipping %d invalid records; first: %s", origin, len(errors), errors[0])
    return records


def catalog_sources(records_dir: Optional[Path], live: list[Source]) -> Callable[[], list[Source]]:
    """Live sources plus one FileSource per <catalog>.json in records_dir, rescanned on every sync.

    A file is ignored when a live source already supplies its catalog.
    """
    live_catalogs = {s.catalog for s in live}

    def sources() -> list[Source]:
        files: list[Source] = []
        if records_dir is not None and records_dir.is_dir():
            files = [FileSource(p) for p in sorted(records_dir.glob("*.json")) if p.stem not in live_catalogs]
        return [*files, *live]

    return sources


class CatalogSync:
    def __init__(self, store: SearchStore, sources: Callable[[], list[Source]], interval_seconds: float):
        if interval_seconds <= 0:
            raise ValueError("interval_seconds must be positive")
        self._store = store
        self._sources = sources
        self._interval = interval_seconds
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.status: dict[str, dict] = {}
        # Set after the first pass in which every source synced or the index held records; never cleared.
        self.ready = threading.Event()

    def run_once(self) -> None:
        try:
            sources = self._sources()
        except Exception:  # noqa: BLE001
            log.exception("search sync: listing sources failed")
            return
        synced = [self._sync(source) for source in sources]
        if self.ready.is_set():
            return
        try:
            if all(synced) or self._store.has_records():
                self.ready.set()
        except Exception:  # noqa: BLE001
            log.exception("search sync: checking the index for records failed")

    def _sync(self, source: Source) -> bool:
        catalog = source.catalog
        try:
            signature = source.signature()
            if signature is None or signature != self._store.catalog_signature(catalog):
                stats = self._store.replace_catalog(catalog, source.load(), signature=signature)
                if stats["changed"] or stats["removed"]:
                    log.info(
                        "search sync: %s now %d records (%d changed, %d removed)",
                        catalog, stats["records"], stats["changed"], stats["removed"],
                    )
            self.status[catalog] = {"ok": True, "at": time.time()}
            return True
        except Exception as exc:  # noqa: BLE001
            log.exception("search sync: catalog %s failed; keeping its previous records", catalog)
            previous = self.status.get(catalog, {})
            self.status[catalog] = {
                "ok": False,
                "at": time.time(),
                "error": f"{type(exc).__name__}: {exc}",
                "last_ok_at": previous.get("at") if previous.get("ok") else previous.get("last_ok_at"),
            }
            return False

    def describe(self) -> dict[str, str]:
        now = time.time()
        described = {}
        for catalog, state in sorted(self.status.copy().items()):
            if state["ok"]:
                described[catalog] = f"ok ({int(now - state['at'])}s ago)"
            else:
                last_ok = state.get("last_ok_at")
                since = f"last ok {int(now - last_ok)}s ago" if last_ok else "never synced"
                described[catalog] = f"failing ({since}): {state['error']}"
        return described

    def start(self) -> None:
        if self._thread is not None:
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, name="search-sync", daemon=True)
        self._thread.start()

    def stop(self, timeout: float = 5) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout)
            self._thread = None

    def _loop(self) -> None:
        while not self._stop.is_set():
            self.run_once()
            self._stop.wait(self._interval)
