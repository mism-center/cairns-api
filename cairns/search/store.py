"""SQLite (FTS5) store behind keyword search.

`source_records` holds every record exactly as its catalog supplied it. The searchable
tables (`records`, `records_fts`, `record_values`) hold the effective view: a record
whose `source_repository:source_identifier` names another record's id hides that record
and takes on its catalogs.
"""
from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Optional

from search.records import TERM_FIELDS, SearchRecord, facet_values

FTS_COLUMNS = ("name", "ids", "short_description", "description", "publications", "terms")

# Bump when what the tables hold for a record changes; connect() drops an index of any other version.
INDEX_VERSION = 1

_TABLES = ("source_records", "catalog_state", "records", "record_values", "records_fts")

_SCHEMA = f"""
CREATE TABLE IF NOT EXISTS source_records (
    id TEXT PRIMARY KEY,
    catalog TEXT NOT NULL,
    replaces TEXT,
    record_json TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_source_records_catalog ON source_records(catalog);
CREATE INDEX IF NOT EXISTS idx_source_records_replaces ON source_records(replaces);

CREATE TABLE IF NOT EXISTS catalog_state (
    catalog TEXT PRIMARY KEY,
    signature TEXT,
    synced_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS records (
    pk INTEGER PRIMARY KEY,
    id TEXT NOT NULL UNIQUE,
    record_json TEXT NOT NULL,
    name TEXT,
    created_at TEXT,
    updated_at TEXT
);
CREATE INDEX IF NOT EXISTS idx_records_name ON records(name COLLATE NOCASE, id);
CREATE INDEX IF NOT EXISTS idx_records_created_at ON records(created_at, id);
CREATE INDEX IF NOT EXISTS idx_records_updated_at ON records(updated_at, id);

CREATE TABLE IF NOT EXISTS record_values (
    field TEXT NOT NULL,
    key TEXT NOT NULL,
    record_pk INTEGER NOT NULL,
    label TEXT NOT NULL,
    PRIMARY KEY (field, key, record_pk)
) WITHOUT ROWID;
CREATE INDEX IF NOT EXISTS idx_record_values_record ON record_values(record_pk);

CREATE VIRTUAL TABLE IF NOT EXISTS records_fts USING fts5(
    {", ".join(FTS_COLUMNS)},
    tokenize = 'porter unicode61 remove_diacritics 2'
);
"""


def normalize_ts(value: datetime) -> str:
    """Fixed-width UTC string, so stored timestamps compare correctly as text. Naive values are taken as UTC."""
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")


def _fts_row(record: SearchRecord) -> tuple[str, ...]:
    term_labels = [t.label for field in TERM_FIELDS for t in getattr(record, field)]
    return (
        record.name,
        " ".join([record.id, *record.alternate_ids]),
        record.short_description or "",
        record.description or "",
        " ".join(p.title for p in record.publications if p.title),
        " ".join(term_labels),
    )


class SearchStore:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self._schema_ready = False

    def connect(self) -> sqlite3.Connection:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self.path), isolation_level=None)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA busy_timeout = 5000")
        conn.execute("PRAGMA temp_store = MEMORY")
        if not self._schema_ready:
            conn.execute("PRAGMA journal_mode = WAL")
            conn.execute("BEGIN IMMEDIATE")
            try:
                if conn.execute("PRAGMA user_version").fetchone()[0] != INDEX_VERSION:
                    # Derived data, rebuilt from the record files and MDSC, so dropping it is safe.
                    for table in _TABLES:
                        conn.execute(f"DROP TABLE IF EXISTS {table}")
                    conn.execute(f"PRAGMA user_version = {INDEX_VERSION}")
                conn.execute("COMMIT")
            except BaseException:
                conn.close()
                raise
            conn.executescript(_SCHEMA)
            self._schema_ready = True
        return conn

    def has_records(self) -> bool:
        conn = self.connect()
        try:
            return conn.execute("SELECT 1 FROM records LIMIT 1").fetchone() is not None
        finally:
            conn.close()

    def replace_catalog(
        self, catalog: str, records: Iterable[SearchRecord], signature: Optional[str] = None
    ) -> dict[str, int]:
        """Make `records` the complete set this catalog supplies; anything it supplied before and omits now is removed.

        `signature` identifies the input (e.g. a file's mtime and size) and is returned by catalog_signature().
        """
        if not catalog or ":" in catalog:
            raise ValueError(f"invalid catalog name: {catalog!r}")
        incoming: dict[str, SearchRecord] = {}
        for record in records:
            if record.catalog != catalog:
                raise ValueError(f"record {record.id!r} does not belong to catalog {catalog!r}")
            if record.id in incoming:
                raise ValueError(f"duplicate record id {record.id!r}")
            incoming[record.id] = record
        incoming_json = {record_id: r.model_dump_json() for record_id, r in incoming.items()}

        conn = self.connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            previous = {
                row["id"]: (row["replaces"], row["record_json"])
                for row in conn.execute(
                    "SELECT id, replaces, record_json FROM source_records WHERE catalog = ?", (catalog,)
                )
            }
            removed = set(previous) - set(incoming)
            changed = {i for i in incoming if i not in previous or previous[i][1] != incoming_json[i]}
            conn.executemany("DELETE FROM source_records WHERE id = ?", [(i,) for i in removed])
            conn.executemany(
                "INSERT OR REPLACE INTO source_records (id, catalog, replaces, record_json) VALUES (?, ?, ?, ?)",
                [(i, catalog, incoming[i].replaces, incoming_json[i]) for i in changed],
            )

            touched = removed | changed
            touched |= {previous[i][0] for i in touched if i in previous and previous[i][0]}
            touched |= {incoming[i].replaces for i in touched if i in incoming and incoming[i].replaces}
            touched |= self._replacers_of(conn, touched)
            for record_id in touched:
                self._refresh(conn, record_id)
            conn.execute(
                "INSERT OR REPLACE INTO catalog_state (catalog, signature, synced_at) VALUES (?, ?, ?)",
                (catalog, signature, normalize_ts(datetime.now(timezone.utc))),
            )
            conn.execute("COMMIT")
        except BaseException:
            if conn.in_transaction:
                conn.execute("ROLLBACK")
            raise
        finally:
            conn.close()

        return {"records": len(incoming), "changed": len(changed), "removed": len(removed)}

    def catalog_signature(self, catalog: str) -> Optional[str]:
        conn = self.connect()
        try:
            row = conn.execute("SELECT signature FROM catalog_state WHERE catalog = ?", (catalog,)).fetchone()
            return row["signature"] if row else None
        finally:
            conn.close()

    @staticmethod
    def _replacers_of(conn: sqlite3.Connection, ids: set[str]) -> set[str]:
        found: set[str] = set()
        id_list = list(ids)
        for start in range(0, len(id_list), 500):
            chunk = id_list[start : start + 500]
            marks = ",".join("?" * len(chunk))
            found.update(
                row["id"]
                for row in conn.execute(f"SELECT id FROM source_records WHERE replaces IN ({marks})", chunk)
            )
        return found

    def _refresh(self, conn: sqlite3.Connection, record_id: str) -> None:
        """Recompute the effective (searchable) form of one record id from source_records."""
        source = conn.execute(
            "SELECT replaces, record_json FROM source_records WHERE id = ?", (record_id,)
        ).fetchone()
        hidden = source is not None and conn.execute(
            "SELECT 1 FROM source_records WHERE replaces = ? AND id != ? LIMIT 1", (record_id, record_id)
        ).fetchone()
        if source is None or hidden:
            self._remove_effective(conn, record_id)
            return

        record = SearchRecord.model_validate_json(source["record_json"])
        if source["replaces"]:
            replaced = conn.execute(
                "SELECT record_json FROM source_records WHERE id = ?", (source["replaces"],)
            ).fetchone()
            if replaced is not None:
                extra = json.loads(replaced["record_json"]).get("catalogs") or []
                record.catalogs = list(dict.fromkeys([*record.catalogs, *extra]))
        self._write_effective(conn, record)

    @staticmethod
    def _remove_effective(conn: sqlite3.Connection, record_id: str) -> Optional[int]:
        row = conn.execute("SELECT pk FROM records WHERE id = ?", (record_id,)).fetchone()
        if row is None:
            return None
        pk = row["pk"]
        conn.execute("DELETE FROM records_fts WHERE rowid = ?", (pk,))
        conn.execute("DELETE FROM record_values WHERE record_pk = ?", (pk,))
        conn.execute("DELETE FROM records WHERE pk = ?", (pk,))
        return pk

    def _write_effective(self, conn: sqlite3.Connection, record: SearchRecord) -> None:
        self._remove_effective(conn, record.id)
        cur = conn.execute(
            "INSERT INTO records (id, record_json, name, created_at, updated_at) VALUES (?, ?, ?, ?, ?)",
            (
                record.id,
                record.model_dump_json(),
                record.name,
                normalize_ts(record.created_at) if record.created_at else None,
                normalize_ts(record.updated_at) if record.updated_at else None,
            ),
        )
        pk = cur.lastrowid
        conn.execute(
            f"INSERT INTO records_fts (rowid, {', '.join(FTS_COLUMNS)}) VALUES (?{', ?' * len(FTS_COLUMNS)})",
            (pk, *_fts_row(record)),
        )
        conn.executemany(
            "INSERT OR IGNORE INTO record_values (field, key, record_pk, label) VALUES (?, ?, ?, ?)",
            [(field, key, pk, label) for field, key, label in facet_values(record)],
        )
