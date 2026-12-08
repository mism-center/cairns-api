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
    collate = " COLLATE NOCASE" if field == "name" else ""
    return f"r.{field} IS NULL, r.{field}{collate} {direction}, r.id"


def _results(conn: sqlite3.Connection, req: SearchRequest, match: Optional[str]) -> list[SearchResult]:
    where, params = _where(req, None)
    if match:
        weights = ", ".join(str(_BM25_WEIGHTS[c]) for c in FTS_COLUMNS)
        sql = (
            f"SELECT r.record_json, -bm25(records_fts, {weights}) AS score "
            f"FROM records_fts JOIN records r ON r.pk = records_fts.rowid "
            f"WHERE records_fts MATCH ? AND {where}"
        )
        params = [match, *params]
    else:
        sql = f"SELECT r.record_json, NULL AS score FROM records r WHERE {where}"
    sql += f" ORDER BY {_order_by(req, bool(match))} LIMIT ? OFFSET ?"
    rows = conn.execute(sql, [*params, req.limit, req.offset]).fetchall()
    return [
        SearchResult(
            record=SearchRecord.model_validate_json(row["record_json"]),
            score=row["score"],
        )
        for row in rows
    ]


def _facet(conn: sqlite3.Connection, req: SearchRequest, match: Optional[str], field: str, size: int) -> Agg:
    where, params = _where(req, match, exclude=field)
    base = "FROM record_values v JOIN records r ON r.pk = v.record_pk WHERE v.field = ?"
    rows = conn.execute(
        f"SELECT v.key, MIN(v.label) AS label, COUNT(*) AS n {base} AND {where} "
        f"GROUP BY v.key ORDER BY n DESC, label COLLATE NOCASE, v.key LIMIT ?",
        [field, *params, size + 1],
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
                    f"SELECT v.key, MIN(v.label) AS label, COUNT(*) AS n {base} AND v.key IN ({marks}) "
                    f"AND {where} GROUP BY v.key",
                    [field, *missing, *params],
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
    where, params = _where(req, match)
    total = conn.execute(f"SELECT COUNT(*) FROM records r WHERE {where}", params).fetchone()[0]
    return SearchResponse(
        total=total,
        results=_results(conn, req, match),
        aggs={
            field: _facet(conn, req, match, field, spec.size or AGG_DEFAULT_SIZE)
            for field, spec in req.aggs.items()
        },
    )
