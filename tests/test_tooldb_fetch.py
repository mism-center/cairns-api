from __future__ import annotations

import json

import pytest

import tooldb_fetch


def _hits(start: int, count: int) -> list[dict]:
    return [{"_id": f"biotools_t{i}", "name": f"T{i}", "_score": 1.0, "_ignored": ["x"]} for i in range(start, start + count)]


@pytest.fixture
def scroll(monkeypatch):
    """NDE query + scroll: 3 records in pages of 2, then BioThings' end-of-scroll reply."""
    pages = [
        {"total": 3, "_scroll_id": "s1", "hits": _hits(0, 2)},
        {"_scroll_id": "s1", "hits": _hits(2, 1)},
        {"success": False, "error": "No results to return."},
    ]
    calls: list[dict] = []

    def fake_get(params):
        calls.append(params)
        return pages[len(calls) - 1]

    monkeypatch.setattr(tooldb_fetch, "_get", fake_get)
    return pages, calls


def test_fetch_follows_the_scroll_to_the_end(scroll):
    _, calls = scroll
    tools = tooldb_fetch.fetch_tools()
    assert [t["_id"] for t in tools] == ["biotools_t0", "biotools_t1", "biotools_t2"]
    assert "_score" not in tools[0] and "_ignored" not in tools[0]
    assert calls[0]["fetch_all"] == "true" and calls[1] == {"scroll_id": "s1"}


def test_fetch_refuses_a_partial_catalog(scroll):
    pages, _ = scroll
    pages[0]["total"] = 4
    with pytest.raises(RuntimeError):
        tooldb_fetch.fetch_tools()


def test_limit_stops_early_and_writes_the_file(scroll, tmp_path):
    out = tmp_path / "tooldb.json"
    tooldb_fetch.main(["--output", str(out), "--limit", "2"])
    assert [t["_id"] for t in json.loads(out.read_text())] == ["biotools_t0", "biotools_t1"]
