from __future__ import annotations

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

import search.query as search_query
from search.api import build_router
from search.query import SearchRequest, run_search
from search.records import SearchRecord
from search.store import SearchStore

ECOLI = {"label": "Escherichia coli", "curie": "ncbitaxon:562"}


def rec(**fields) -> SearchRecord:
    catalog = fields["id"].split(":", 1)[0]
    base = {"catalogs": [catalog], "resource_type": "model"}
    return SearchRecord.model_validate({**base, **fields})


VIVA = rec(
    id="mdsc:5fcc2140",
    name="viva-munk",
    short_description="multi-cell simulations with pymunk 2d physics",
    description="A composable framework for simulating populations of growing, dividing cells",
    organisms=[ECOLI],
    biological_processes=[{"label": "chemotaxis", "curie": "go:0006935"}],
    mdsc={"runnable": False},
    created_at="2026-10-13T14:23:49Z",
)
RUNNER = rec(
    id="mdsc:runner",
    name="Runnable cell model",
    organisms=[{"label": "Escherichia coli", "curie": None}],
    mdsc={"runnable": True},
    created_at="2025-01-01T00:00:00Z",
)
EPSP = rec(
    id="biomodels:MODEL6613849442",
    alternate_ids=["biomodels:BIOMD0000000001"],
    name="Edelstein1996 - EPSP ACh event",
    organisms=[{"label": "Tetronarce californica", "curie": "ncbitaxon:7787"}],
    model_class=[{"label": "ordinary differential equation model", "curie": "mamo:0000046"}],
    created_at="2024-09-02T10:00:00Z",
)
CHEMO = rec(id="biomodels:MODEL2", name="Chemotaxis receptor model", organisms=[ECOLI])
CHOPCHOP = rec(
    id="tooldb:biotools_chopchop",
    resource_type="tool",
    name="CHOPCHOP",
    description="Selects target sites for CRISPR-directed mutagenesis.",
    topics=[{"label": "Genomics", "curie": "edam.topic:0622"}],
)


@pytest.fixture
def store(tmp_path) -> SearchStore:
    s = SearchStore(tmp_path / "search.sqlite")
    s.replace_catalog("mdsc", [VIVA, RUNNER])
    s.replace_catalog("biomodels", [EPSP, CHEMO])
    s.replace_catalog("tooldb", [CHOPCHOP])
    return s


def search(store: SearchStore, **body):
    conn = store.connect()
    try:
        return run_search(conn, SearchRequest.model_validate(body))
    finally:
        conn.close()


def ids(resp) -> list[str]:
    return [r.record.id for r in resp.results]


def buckets(resp, field) -> dict:
    return {b.key: b.count for b in resp.aggs[field].buckets}


def test_name_match_outranks_term_match(store):
    resp = search(store, query="chemotaxis")
    assert ids(resp) == ["biomodels:MODEL2", "mdsc:5fcc2140"]
    assert resp.total == 2
    assert resp.results[0].score > resp.results[1].score


def test_last_word_matches_as_prefix(store):
    assert set(ids(search(store, query="chemo"))) == {"biomodels:MODEL2", "mdsc:5fcc2140"}


def test_all_words_must_match(store):
    assert ids(search(store, query="chemotaxis receptor")) == ["biomodels:MODEL2"]


@pytest.mark.parametrize(
    "query, found",
    [
        ("biomodels:MODEL6613849442", "biomodels:MODEL6613849442"),
        ("biomodels:BIOMD0000000001", "biomodels:MODEL6613849442"),
        ("BIOMD0000000001", "biomodels:MODEL6613849442"),
        ("mdsc:5fcc2140", "mdsc:5fcc2140"),
        ("5fcc2140", "mdsc:5fcc2140"),
    ],
)
def test_ids_and_alternate_ids_are_searchable_in_full_or_local_form(store, query, found):
    assert ids(search(store, query=query)) == [found]


@pytest.mark.parametrize("query", ['NEAR("x" OR', '"unbalanced', "a:b* -c", "AND", "*", "^"])
def test_fts_syntax_in_query_is_literal(store, query):
    search(store, query=query)


@pytest.mark.parametrize("query", [None, "", "   ", "!!!"])
def test_no_query_browses_everything_newest_first_nulls_last(store, query):
    resp = search(store, query=query)
    assert resp.total == 5
    assert ids(resp) == [
        "mdsc:5fcc2140",
        "mdsc:runner",
        "biomodels:MODEL6613849442",
        "tooldb:biotools_chopchop",
        "biomodels:MODEL2",
    ]
    assert all(r.score is None for r in resp.results)


def test_filter_values_are_any_of_and_fields_are_all_of(store):
    resp = search(store, filters={"resource_type": ["model"], "organisms": ["ncbitaxon:562"]})
    assert set(ids(resp)) == {"mdsc:5fcc2140", "biomodels:MODEL2"}
    resp = search(store, filters={"organisms": ["ncbitaxon:562", "Escherichia coli"]})
    assert set(ids(resp)) == {"mdsc:5fcc2140", "biomodels:MODEL2", "mdsc:runner"}


def test_empty_filter_list_is_ignored(store):
    assert search(store, filters={"organisms": []}).total == 5


def test_missing_values_never_match_a_filter(store):
    assert ids(search(store, filters={"mdsc.runnable": [False]})) == ["mdsc:5fcc2140"]
    resp = search(store, filters={"created_at": {"gte": "2000-01-01"}})
    assert set(ids(resp)) == {"mdsc:5fcc2140", "mdsc:runner", "biomodels:MODEL6613849442"}


def test_created_at_date_bounds_are_inclusive(store):
    resp = search(store, filters={"created_at": {"gte": "2024-09-02", "lte": "2026-10-13"}})
    assert set(ids(resp)) == {"mdsc:5fcc2140", "mdsc:runner", "biomodels:MODEL6613849442"}
    resp = search(store, filters={"created_at": {"lte": "2026-10-13T14:00:00Z"}})
    assert set(ids(resp)) == {"mdsc:runner", "biomodels:MODEL6613849442"}


def test_facet_counts_ignore_their_own_filter(store):
    resp = search(
        store,
        filters={"resource_type": ["model"]},
        aggs={"resource_type": {}, "organisms": {}},
    )
    assert resp.total == 4
    assert buckets(resp, "resource_type") == {"model": 4, "tool": 1}
    assert buckets(resp, "organisms") == {"ncbitaxon:562": 2, "ncbitaxon:7787": 1, "Escherichia coli": 1}


def test_facets_respect_the_query(store):
    resp = search(store, query="chemotaxis", aggs={"catalogs": {}})
    assert buckets(resp, "catalogs") == {"biomodels": 1, "mdsc": 1}


def test_bucket_label_is_the_term_label(store):
    resp = search(store, aggs={"model_class": {}})
    [bucket] = resp.aggs["model_class"].buckets
    assert (bucket.key, bucket.label, bucket.count) == ("mamo:0000046", "ordinary differential equation model", 1)


def test_size_truncates_but_selected_values_are_always_returned(store):
    resp = search(
        store,
        filters={"organisms": ["ncbitaxon:7787", "ncbitaxon:0"]},
        aggs={"organisms": {"size": 1}},
    )
    agg = resp.aggs["organisms"]
    assert agg.truncated is True
    assert [(b.key, b.label, b.count) for b in agg.buckets] == [
        ("ncbitaxon:562", "Escherichia coli", 2),
        ("ncbitaxon:7787", "Tetronarce californica", 1),
        ("ncbitaxon:0", "ncbitaxon:0", 0),
    ]
    assert search(store, aggs={"resource_type": {"size": 2}}).aggs["resource_type"].truncated is False


def test_boolean_facet_keys_are_booleans(store):
    assert buckets(search(store, aggs={"mdsc.runnable": {}}), "mdsc.runnable") == {True: 1, False: 1}


def test_sort_by_name_is_case_insensitive_and_pages(store):
    resp = search(store, sort={"field": "name"})
    assert [r.record.name for r in resp.results] == [
        "Chemotaxis receptor model",
        "CHOPCHOP",
        "Edelstein1996 - EPSP ACh event",
        "Runnable cell model",
        "viva-munk",
    ]
    page = search(store, sort={"field": "name"}, limit=2, offset=2)
    assert [r.record.name for r in page.results] == ["Edelstein1996 - EPSP ACh event", "Runnable cell model"]
    assert page.total == 5


def test_sort_by_created_at_ascending_keeps_nulls_last(store):
    resp = search(store, sort={"field": "created_at", "order": "asc"})
    assert ids(resp)[:3] == ["biomodels:MODEL6613849442", "mdsc:runner", "mdsc:5fcc2140"]


def test_one_search_reads_one_snapshot_while_a_sync_commits(store, monkeypatch):
    before = ids(search(store))
    real_facet = search_query._facet
    synced = []

    def facet_after_a_sync(*args, **kwargs):
        if not synced:
            new = [rec(id=f"biomodels:NEW{i}", name=f"new {i}") for i in range(3)]
            synced.append(SearchStore(store.path).replace_catalog("biomodels", new))
        return real_facet(*args, **kwargs)

    monkeypatch.setattr(search_query, "_facet", facet_after_a_sync)
    resp = search(store, aggs={"resource_type": {}})
    assert synced
    assert resp.total == sum(buckets(resp, "resource_type").values()) == 5
    assert ids(resp) == before
    assert search(store).total == 6


IMPORT = rec(
    id="mdsc:imported",
    catalogs=["mdsc"],
    name="EPSP model imported into MDSC",
    source_repository="biomodels",
    source_identifier="MODEL6613849442",
    alternate_ids=["biomodels:MODEL6613849442", "biomodels:BIOMD0000000001"],
)


def test_import_replaces_the_upstream_record_and_merges_catalogs(store):
    store.replace_catalog("mdsc", [VIVA, RUNNER, IMPORT])
    resp = search(store, query="BIOMD0000000001", aggs={"catalogs": {}})
    assert ids(resp) == ["mdsc:imported"]
    assert resp.results[0].record.catalogs == ["mdsc", "biomodels"]
    assert buckets(resp, "catalogs") == {"mdsc": 1, "biomodels": 1}
    assert search(store).total == 5


def test_replaced_record_stays_hidden_when_its_catalog_is_reingested(store):
    store.replace_catalog("mdsc", [VIVA, RUNNER, IMPORT])
    store.replace_catalog("biomodels", [EPSP, CHEMO])
    assert "biomodels:MODEL6613849442" not in ids(search(store))


def test_withdrawn_import_restores_the_upstream_record(store):
    store.replace_catalog("mdsc", [VIVA, RUNNER, IMPORT])
    store.replace_catalog("mdsc", [VIVA, RUNNER])
    resp = search(store, query="BIOMD0000000001")
    assert ids(resp) == ["biomodels:MODEL6613849442"]
    assert resp.results[0].record.catalogs == ["biomodels"]


def test_replace_catalog_drops_records_no_longer_supplied(store):
    stats = store.replace_catalog("mdsc", [VIVA])
    assert stats == {"records": 1, "changed": 0, "removed": 1}
    assert "mdsc:runner" not in ids(search(store))
    assert search(store, query="runnable").total == 0


def test_replace_catalog_rejects_records_from_another_catalog(store):
    with pytest.raises(ValueError):
        store.replace_catalog("mdsc", [EPSP])
    assert search(store).total == 5


@pytest.fixture
def client(store) -> TestClient:
    app = FastAPI()
    app.include_router(build_router(store))
    return TestClient(app)


def test_endpoint_response_shape(client):
    resp = client.post(
        "/search",
        json={"query": "viva", "aggs": {"mdsc.runnable": {}}, "filters": {"mdsc.runnable": [False]}},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["total"] == 1
    [result] = body["results"]
    assert set(result) == {"record", "score", "why_matched"}
    assert result["record"]["id"] == "mdsc:5fcc2140"
    assert result["record"]["created_at"].startswith("2026-10-13T14:23:49")
    assert body["aggs"]["mdsc.runnable"] == {
        "buckets": [{"key": False, "label": "false", "count": 1}],
        "truncated": False,
    }


@pytest.mark.parametrize(
    "body",
    [
        {"filters": {"nope": ["x"]}},
        {"filters": {"created_at": ["2026-01-01"]}},
        {"filters": {"organisms": {"gte": "2026-01-01"}}},
        {"filters": {"organisms": [True]}},
        {"filters": {"mdsc.runnable": ["true"]}},
        {"filters": {"created_at": {"gte": "yesterday"}}},
        {"filters": {"created_at": {"lte": "9999-12-31"}}},
        {"filters": {"created_at": {"gte": "0001-01-01T00:00:00+05:00"}}},
        {"aggs": {"created_at": {}}},
        {"aggs": {"organisms": {"size": 101}}},
        {"limit": 0},
        {"limit": 101},
        {"offset": -1},
        {"sort": {"field": "score"}},
        {"input_type": "keyword"},
    ],
)
def test_endpoint_rejects_invalid_requests(client, body):
    assert client.post("/search", json=body).status_code == 422


def test_semantic_mode_is_not_available_yet(client):
    assert client.post("/search", json={"mode": "semantic", "query": "x"}).status_code == 501
