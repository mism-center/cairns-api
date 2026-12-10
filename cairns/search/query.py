"""POST /search contract and keyword-mode execution against SearchStore."""
from __future__ import annotations

import re
import sqlite3
from datetime import date, datetime, timedelta
from typing import Literal, Optional, Union

from pydantic import BaseModel, ConfigDict, Field, StrictBool, StrictStr, field_validator, model_validator

from search.records import BOOL_FIELDS, FACET_FIELDS, RANGE_FIELDS, SearchRecord
from search.store import FTS_COLUMNS, normalize_ts

AGG_DEFAULT_SIZE = 10
AGG_MAX_SIZE = 100
_BM25_WEIGHTS = {
    "name": 10.0,
    "ids": 8.0,
    "short_description": 4.0,
    "description": 1.0,
    "publications": 2.0,
    "terms": 3.0,
}
# Matches what FTS5's unicode61 tokenizer treats as a token, so user input can never inject FTS5 syntax.
_TOKEN = re.compile(r"[^\W_]+")


class DateRange(BaseModel):
    model_config = ConfigDict(extra="forbid")

    gte: Optional[Union[date, datetime]] = None
    lte: Optional[Union[date, datetime]] = None

    @field_validator("gte", "lte", mode="before")
    @classmethod
    def _parse(cls, value):
        if value is None or isinstance(value, (date, datetime)):
            return value
        text = str(value)
        if len(text) == 10:
            return date.fromisoformat(text)
        return datetime.fromisoformat(text.replace("Z", "+00:00"))

    @model_validator(mode="after")
    def _check_bounds(self) -> "DateRange":
        try:
            _range_clauses("created_at", self)
        except OverflowError as exc:
            raise ValueError(f"date out of range: {exc}") from exc
        return self


class AggSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    size: Optional[int] = Field(default=None, ge=1, le=AGG_MAX_SIZE)


class SortSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    field: Literal["_score", "name", "created_at", "updated_at"] = "_score"
    order: Optional[Literal["asc", "desc"]] = Field(
        default=None, description="Defaults to asc for name, desc otherwise."
    )


class SearchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    mode: Literal["keyword", "semantic"] = "keyword"
    query: Optional[str] = None
    filters: dict[str, Union[list[Union[StrictBool, StrictStr]], DateRange]] = {}
    aggs: dict[str, AggSpec] = {}
    sort: SortSpec = SortSpec()
    limit: int = Field(default=25, ge=1, le=100)
    offset: int = Field(default=0, ge=0)

    @model_validator(mode="after")
    def _check_fields(self) -> "SearchRequest":
        for field, value in self.filters.items():
            if field in RANGE_FIELDS:
                if not isinstance(value, DateRange):
                    raise ValueError(f"filter {field!r} takes a {{gte, lte}} range")
            elif field in FACET_FIELDS:
                if not isinstance(value, list):
                    raise ValueError(f"filter {field!r} takes a list of values")
                expected = bool if field in BOOL_FIELDS else str
                if any(type(v) is not expected for v in value):
                    raise ValueError(f"filter {field!r} takes {expected.__name__} values")
            else:
                raise ValueError(f"unknown filter field {field!r}")
        unknown = sorted(set(self.aggs) - set(FACET_FIELDS))
        if unknown:
            raise ValueError(f"unknown agg field(s): {', '.join(unknown)}")
        return self


class SearchResult(BaseModel):
    record: SearchRecord
    score: Optional[float] = Field(description="Orders results within one response; null when there is no query.")
    why_matched: list[str] = []


class Bucket(BaseModel):
    key: Union[StrictBool, str]
    label: str
    count: int


class Agg(BaseModel):
    buckets: list[Bucket]
    truncated: bool


class SearchResponse(BaseModel):
    total: int
    results: list[SearchResult]
    aggs: dict[str, Agg] = {}


def fts_match(query: Optional[str]) -> Optional[str]:
    """All words must match; the last one also matches as a prefix. None when there is nothing to match on."""
    tokens = _TOKEN.findall(query or "")
    if not tokens:
        return None
    return " ".join(f'"{t}"' for t in tokens) + "*"


def _encode_key(field: str, value: Union[bool, str]) -> str:
    if field in BOOL_FIELDS:
        return "true" if value else "false"
    return str(value)


def _decode_key(field: str, key: str) -> Union[bool, str]:
    if field in BOOL_FIELDS:
        return key == "true"
    return key


def _range_clauses(column: str, rng: DateRange) -> tuple[list[str], list[str]]:
    clauses, params = [f"r.{column} IS NOT NULL"], []
    if rng.gte is not None:
        clauses.append(f"r.{column} >= ?")
        params.append(normalize_ts(rng.gte) if isinstance(rng.gte, datetime) else rng.gte.isoformat())
    if rng.lte is not None:
        if isinstance(rng.lte, datetime):
            clauses.append(f"r.{column} <= ?")
            params.append(normalize_ts(rng.lte))
        else:
            clauses.append(f"r.{column} < ?")
            params.append((rng.lte + timedelta(days=1)).isoformat())
    return clauses, params


def _where(req: SearchRequest, match: Optional[str], exclude: Optional[str] = None) -> tuple[str, list]:
    clauses: list[str] = []
    params: list = []
    if match:
        clauses.append("r.pk IN (SELECT rowid FROM records_fts WHERE records_fts MATCH ?)")
        params.append(match)
    for field, value in req.filters.items():
        if field == exclude:
            continue
        if isinstance(value, DateRange):
            more, more_params = _range_clauses(field, value)
            clauses.extend(more)
            params.extend(more_params)
            continue
        keys = list(dict.fromkeys(_encode_key(field, v) for v in value))
        if not keys:
            continue
        marks = ",".join("?" * len(keys))
        clauses.append(f"r.pk IN (SELECT record_pk FROM record_values WHERE field = ? AND key IN ({marks}))")
        params.extend([field, *keys])
    return " AND ".join(clauses) or "1", params


def _order_by(req: SearchRequest, has_match: bool) -> str:
    field = req.sort.field
    order = req.sort.order or ("asc" if field == "name" else "desc")
    if field == "_score" and not has_match:
        field, order = "created_at", "desc"
    direction = order.upper()
    if field == "_score":
        return f"score {direction}, r.id"
    if field == "name":
        return f"r.name COLLATE NOCASE {direction}, r.id {direction}"
    # The tie-break follows the sort direction so the (column, id) index can serve the ordering.
    return f"r.{field} {direction} NULLS LAST, r.id {direction}"


class _MatchedSets:
    """Temp tables of matching record pks, built once per request and shared by total, results and facets.

    None stands for "every record" (no query, no filters).
    """

    def __init__(self, conn: sqlite3.Connection, req: SearchRequest, match: Optional[str]):
        self._conn, self._req, self._match = conn, req, match
        self._tables: dict[Optional[str], Optional[str]] = {}

    def table(self, exclude: Optional[str] = None) -> Optional[str]:
        """Pks matching the query and every filter except `exclude`'s; the full set also carries bm25 scores."""
        filtered = self._req.filters.get(exclude) if exclude else None
        if not (isinstance(filtered, list) and filtered):
            exclude = None
        if exclude not in self._tables:
            self._tables[exclude] = self._build(exclude)
        return self._tables[exclude]

    def _build(self, exclude: Optional[str]) -> Optional[str]:
        if not self._match:
            where, params = _where(self._req, None, exclude)
            if where == "1":
                return None
            select = f"SELECT r.pk, NULL FROM records r WHERE {where}"
        elif exclude is None:
            where, params = _where(self._req, None)
            weights = ", ".join(str(_BM25_WEIGHTS[c]) for c in FTS_COLUMNS)
            select = (
                f"SELECT r.pk, -bm25(records_fts, {weights}) FROM records_fts "
                f"JOIN records r ON r.pk = records_fts.rowid WHERE records_fts MATCH ? AND {where}"
            )
            params = [self._match, *params]
        else:
            where, params = _where(self._req, self._match, exclude)
            select = f"SELECT r.pk, NULL FROM records r WHERE {where}"
        name = f"search_matched_{len(self._tables)}"
        self._conn.execute(f"CREATE TEMP TABLE {name} (pk INTEGER PRIMARY KEY, score REAL)")
        self._conn.execute(f"INSERT INTO {name} (pk, score) {select}", params)
        return name

    def drop(self) -> None:
        for name in self._tables.values():
            if name:
                self._conn.execute(f"DROP TABLE IF EXISTS temp.{name}")


def _results(
    conn: sqlite3.Connection, req: SearchRequest, match: Optional[str], matched: Optional[str]
) -> list[SearchResult]:
    if match:
        sql = f"SELECT r.record_json, m.score AS score FROM {matched} m JOIN records r ON r.pk = m.pk"
    elif matched:
        sql = f"SELECT r.record_json, NULL AS score FROM records r WHERE r.pk IN (SELECT pk FROM {matched})"
    else:
        sql = "SELECT r.record_json, NULL AS score FROM records r"
    sql += f" ORDER BY {_order_by(req, bool(match))} LIMIT ? OFFSET ?"
    rows = conn.execute(sql, [req.limit, req.offset]).fetchall()
    return [
        SearchResult(
            record=SearchRecord.model_validate_json(row["record_json"]),
            score=row["score"],
        )
        for row in rows
    ]


def _facet(conn: sqlite3.Connection, req: SearchRequest, field: str, size: int, matched: Optional[str]) -> Agg:
    within = f" AND record_pk IN (SELECT pk FROM {matched})" if matched else ""
    rows = conn.execute(
        f"SELECT key, MIN(label) AS label, COUNT(*) AS n FROM record_values WHERE field = ?{within} "
        f"GROUP BY key ORDER BY n DESC, label COLLATE NOCASE, key LIMIT ?",
        [field, size + 1],
    ).fetchall()
    truncated = len(rows) > size
    buckets = [(row["key"], row["label"], row["n"]) for row in rows[:size]]

    selected = req.filters.get(field)
    if isinstance(selected, list):
        shown = {key for key, _, _ in buckets}
        missing = [k for k in dict.fromkeys(_encode_key(field, v) for v in selected) if k not in shown]
        if missing:
            marks = ",".join("?" * len(missing))
            found = {
                row["key"]: (row["label"], row["n"])
                for row in conn.execute(
                    f"SELECT key, MIN(label) AS label, COUNT(*) AS n FROM record_values "
                    f"WHERE field = ? AND key IN ({marks}){within} GROUP BY key",
                    [field, *missing],
                )
            }
            for key in missing:
                if key in found:
                    label, count = found[key]
                else:
                    any_label = conn.execute(
                        "SELECT label FROM record_values WHERE field = ? AND key = ? LIMIT 1", (field, key)
                    ).fetchone()
                    label, count = (any_label["label"] if any_label else key), 0
                buckets.append((key, label, count))

    return Agg(
        buckets=[Bucket(key=_decode_key(field, key), label=label, count=n) for key, label, n in buckets],
        truncated=truncated,
    )


def run_search(conn: sqlite3.Connection, req: SearchRequest) -> SearchResponse:
    match = fts_match(req.query)
    sets = _MatchedSets(conn, req, match)
    # One read transaction, so total, results and facets come from the same snapshot while a sync commits.
    own_transaction = not conn.in_transaction
    if own_transaction:
        conn.execute("BEGIN")
    try:
        matched = sets.table()
        total_sql = f"SELECT COUNT(*) FROM {matched}" if matched else "SELECT COUNT(*) FROM records"
        return SearchResponse(
            total=conn.execute(total_sql).fetchone()[0],
            results=_results(conn, req, match, matched),
            aggs={
                field: _facet(conn, req, field, spec.size or AGG_DEFAULT_SIZE, sets.table(exclude=field))
                for field, spec in req.aggs.items()
            },
        )
    finally:
        sets.drop()
        if own_transaction and conn.in_transaction:
            conn.execute("COMMIT")
