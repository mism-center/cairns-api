from __future__ import annotations

import json
import os
import sqlite3
import time
from pathlib import Path

import pytest

import build_search_records
from search.query import SearchRequest, run_search
from search.records import SearchRecord
from search.store import INDEX_VERSION, SearchStore
from search.sync import CatalogSync, FileSource, catalog_sources

REPO = Path(__file__).resolve().parents[1]


def rec(record_id: str, name: str) -> SearchRecord:
    return SearchRecord(id=record_id, catalogs=[record_id.split(":")[0]], resource_type="model", name=name)


def names(store: SearchStore, **body) -> list[str]:
    conn = store.connect()
    try:
        resp = run_search(conn, SearchRequest.model_validate({"sort": {"field": "name"}, **body}))
        return [r.record.name for r in resp.results]
    finally:
        conn.close()


def pks(store: SearchStore) -> dict[str, int]:
    conn = store.connect()
    try:
        return {row["id"]: row["pk"] for row in conn.execute("SELECT id, pk FROM records")}
    finally:
        conn.close()


@pytest.fixture
def store(tmp_path) -> SearchStore:
    return SearchStore(tmp_path / "search.sqlite")


def test_reingesting_unchanged_records_rewrites_nothing(store):
    records = [rec("mdsc:a", "alpha"), rec("mdsc:b", "beta")]
    assert store.replace_catalog("mdsc", records)["changed"] == 2
    before = pks(store)
    assert store.replace_catalog("mdsc", records) == {"records": 2, "changed": 0, "removed": 0}
    assert pks(store) == before


def test_changed_record_is_reindexed(store):
    store.replace_catalog("mdsc", [rec("mdsc:a", "alpha"), rec("mdsc:b", "beta")])
    stats = store.replace_catalog("mdsc", [rec("mdsc:a", "gamma"), rec("mdsc:b", "beta")])
    assert stats["changed"] == 1
    assert names(store, query="gamma") == ["gamma"]
    assert names(store, query="alpha") == []


def test_catalog_signature_is_recorded(store):
    store.replace_catalog("tooldb", [rec("tooldb:x", "x")], signature="123:456")
    assert store.catalog_signature("tooldb") == "123:456"
    assert store.catalog_signature("biomodels") is None


def test_index_of_another_version_is_rebuilt_empty(tmp_path):
    path = tmp_path / "search.sqlite"
    SearchStore(path).replace_catalog("tooldb", [rec("tooldb:x", "xenon")], signature="123:456")
    assert names(SearchStore(path)) == ["xenon"]

    conn = sqlite3.connect(path)
    conn.execute(f"PRAGMA user_version = {INDEX_VERSION + 1}")
    conn.close()

    reopened = SearchStore(path)
    assert names(reopened) == []
    assert reopened.catalog_signature("tooldb") is None
    conn = reopened.connect()
    try:
        assert conn.execute("PRAGMA user_version").fetchone()[0] == INDEX_VERSION
    finally:
        conn.close()


def write_records(path: Path, records: list[SearchRecord], mtime_ns: int) -> None:
    path.write_text(json.dumps([json.loads(r.model_dump_json()) for r in records]), encoding="utf-8")
    os.utime(path, ns=(mtime_ns, mtime_ns))


class CountingStore(SearchStore):
    def __init__(self, path):
        super().__init__(path)
        self.replaced: list[str] = []

    def replace_catalog(self, catalog, records, signature=None):
        self.replaced.append(catalog)
        return super().replace_catalog(catalog, records, signature)


def test_file_catalog_reloads_only_when_the_file_changes(tmp_path):
    store = CountingStore(tmp_path / "search.sqlite")
    records_dir = tmp_path / "records"
    records_dir.mkdir()
    path = records_dir / "tooldb.json"
    write_records(path, [rec("tooldb:x", "xenon")], mtime_ns=1_000_000_000)
    sync = CatalogSync(store, catalog_sources(records_dir, []), interval_seconds=60)

    sync.run_once()
    sync.run_once()
    assert store.replaced == ["tooldb"]
    assert names(store) == ["xenon"]

    write_records(path, [rec("tooldb:x", "xenon"), rec("tooldb:y", "yttrium")], mtime_ns=2_000_000_000)
    sync.run_once()
    assert store.replaced == ["tooldb", "tooldb"]
    assert names(store) == ["xenon", "yttrium"]


def test_file_catalog_is_skipped_after_restart_when_unchanged(tmp_path):
    records_dir = tmp_path / "records"
    records_dir.mkdir()
    write_records(records_dir / "tooldb.json", [rec("tooldb:x", "xenon")], mtime_ns=1_000_000_000)
    CatalogSync(SearchStore(tmp_path / "s.sqlite"), catalog_sources(records_dir, []), 60).run_once()

    restarted = CountingStore(tmp_path / "s.sqlite")
    CatalogSync(restarted, catalog_sources(records_dir, []), 60).run_once()
    assert restarted.replaced == []


class LiveSource:
    catalog = "mdsc"

    def __init__(self, records):
        self.records = records
        self.error: Exception | None = None

    def signature(self):
        return None

    def load(self):
        if self.error:
            raise self.error
        return self.records


def test_failing_source_keeps_its_previous_records(store):
    live = LiveSource([rec("mdsc:a", "alpha")])
    sync = CatalogSync(store, catalog_sources(None, [live]), interval_seconds=60)
    sync.run_once()
    assert sync.describe()["mdsc"].startswith("ok")

    live.error = ConnectionError("MDSC unreachable")
    sync.run_once()
    assert names(store) == ["alpha"]
    assert sync.describe()["mdsc"].startswith("failing (last ok ")
    assert "ConnectionError: MDSC unreachable" in sync.describe()["mdsc"]


def test_not_ready_while_every_pass_fails_on_an_empty_index_and_ready_stays_set(store):
    live = LiveSource([])
    live.error = ConnectionError("MDSC unreachable")
    sync = CatalogSync(store, catalog_sources(None, [live]), interval_seconds=60)
    sync.run_once()
    assert not sync.ready.is_set()

    live.error = None
    sync.run_once()
    assert sync.ready.is_set()

    live.error = ConnectionError("MDSC unreachable")
    sync.run_once()
    assert sync.ready.is_set()


def test_ready_when_a_source_fails_but_another_loaded_records(store, tmp_path):
    write_records(tmp_path / "tooldb.json", [rec("tooldb:x", "xenon")], mtime_ns=1_000_000_000)
    failing = LiveSource([])
    failing.error = ConnectionError("MDSC unreachable")
    sync = CatalogSync(store, catalog_sources(tmp_path, [failing]), interval_seconds=60)
    sync.run_once()
    assert sync.ready.is_set()


def test_ready_when_every_source_synced_even_with_nothing_to_load(store):
    sync = CatalogSync(store, catalog_sources(None, [LiveSource([])]), interval_seconds=60)
    sync.run_once()
    assert sync.ready.is_set()
    assert not store.has_records()


def test_file_source_skips_invalid_records(tmp_path):
    path = tmp_path / "tooldb.json"
    path.write_text(
        json.dumps([json.loads(rec("tooldb:x", "xenon").model_dump_json()), {"id": "tooldb:bad"}]),
        encoding="utf-8",
    )
    assert [r.id for r in FileSource(path).load()] == ["tooldb:x"]


def test_file_source_with_no_valid_record_fails_and_keeps_the_catalog(store, tmp_path):
    path = tmp_path / "tooldb.json"
    write_records(path, [rec("tooldb:x", "xenon")], mtime_ns=1_000_000_000)
    sync = CatalogSync(store, catalog_sources(tmp_path, []), interval_seconds=60)
    sync.run_once()

    path.write_text(json.dumps([{"id": "tooldb:bad"}, {"id": "tooldb:worse"}]), encoding="utf-8")
    os.utime(path, ns=(2_000_000_000, 2_000_000_000))
    with pytest.raises(ValueError):
        FileSource(path).load()
    sync.run_once()
    assert names(store) == ["xenon"]
    assert sync.describe()["tooldb"].startswith("failing")


def test_live_source_wins_over_a_file_for_the_same_catalog(store, tmp_path):
    write_records(tmp_path / "mdsc.json", [rec("mdsc:stale", "stale")], mtime_ns=1_000_000_000)
    sync = CatalogSync(store, catalog_sources(tmp_path, [LiveSource([rec("mdsc:a", "alpha")])]), 60)
    sync.run_once()
    assert names(store) == ["alpha"]


def test_background_thread_syncs_on_start(store):
    sync = CatalogSync(store, catalog_sources(None, [LiveSource([rec("mdsc:a", "alpha")])]), 3600)
    sync.start()
    try:
        deadline = time.time() + 5
        while "mdsc" not in sync.status and time.time() < deadline:
            time.sleep(0.02)
    finally:
        sync.stop()
    assert names(store) == ["alpha"]


def test_interval_must_be_positive(store):
    with pytest.raises(ValueError):
        CatalogSync(store, catalog_sources(None, []), 0)


GO_OBO = "[Term]\nid: GO:0019226\nname: transmission of nerve impulse\nnamespace: biological_process\n"


@pytest.fixture
def go_obo(tmp_path) -> Path:
    path = tmp_path / "go-basic.obo"
    path.write_text(GO_OBO, encoding="utf-8")
    return path


@pytest.fixture
def no_downloads(monkeypatch):
    def refuse(url, path):
        raise AssertionError(f"unexpected download of {url}")

    monkeypatch.setattr(build_search_records, "_download", refuse)


def test_build_writes_per_catalog_files_the_sync_can_load(tmp_path, go_obo, no_downloads):
    fetched = [
        {
            "_id": "biomodels_biomd0000000001",
            "raw_metadata": {
                "submissionId": "MODEL6613849442",
                "curationStatus": "CURATED",
                "name": "EPSP",
                "modelLevelAnnotations": [{"uri": "http://identifiers.org/go/GO:0019226", "name": "x"}],
            },
        },
        {"_id": "unreleased", "raw_metadata": {"submissionId": "MODEL2602050001", "name": "MODEL2602050001"}},
        {"_id": "broken", "raw_metadata": {"curationStatus": "CURATED", "name": "no submissionId"}},
    ]
    (tmp_path / "biomodels.json").write_text(json.dumps(fetched), encoding="utf-8")
    out = tmp_path / "search_records"

    build_search_records.main(
        [
            "--biomodels", str(tmp_path / "biomodels.json"),
            "--go-obo", str(go_obo),
            "--tooldb", str(REPO / "examples" / "tooldb_demo.json"),
            "--tooldb-limit", "3",
            "--output-dir", str(out),
        ]
    )

    assert sorted(p.name for p in out.iterdir()) == ["biomodels.json", "tooldb.json"]
    [record] = FileSource(out / "biomodels.json").load()
    assert record.id == "biomodels:MODEL6613849442"
    assert [t.label for t in record.biological_processes] == ["transmission of nerve impulse"]
    assert len(FileSource(out / "tooldb.json").load()) == 3


def test_build_requires_go_for_biomodels(tmp_path):
    with pytest.raises(SystemExit):
        build_search_records.main(["--biomodels", "x.json", "--output-dir", str(tmp_path)])


def test_build_leaves_existing_file_when_source_is_missing(tmp_path, go_obo, no_downloads):
    out = tmp_path / "search_records"
    out.mkdir()
    (out / "biomodels.json").write_text("[]", encoding="utf-8")
    build_search_records.main(
        ["--biomodels", str(tmp_path / "absent.json"), "--go-obo", str(go_obo), "--output-dir", str(out)]
    )
    assert (out / "biomodels.json").read_text(encoding="utf-8") == "[]"


def test_stale_go_is_refreshed(tmp_path, go_obo, monkeypatch):
    os.utime(go_obo, (0, 0))
    downloaded = []

    def fake_download(url, path):
        downloaded.append(url)
        path.write_text(GO_OBO.replace("transmission", "refreshed transmission"), encoding="utf-8")

    monkeypatch.setattr(build_search_records, "_download", fake_download)
    go = build_search_records.load_gene_ontology(go_obo, "https://go.example/go-basic.obo", max_age_days=30)
    assert downloaded == ["https://go.example/go-basic.obo"]
    assert go.resolve("go:0019226").label == "refreshed transmission of nerve impulse"


def test_failed_go_refresh_falls_back_to_the_cached_file(tmp_path, go_obo, monkeypatch):
    os.utime(go_obo, (0, 0))

    def failing_download(url, path):
        raise ConnectionError("offline")

    monkeypatch.setattr(build_search_records, "_download", failing_download)
    go = build_search_records.load_gene_ontology(go_obo, "https://go.example/go-basic.obo", max_age_days=30)
    assert go.resolve("go:0019226") is not None
    with pytest.raises(ConnectionError):
        build_search_records.load_gene_ontology(tmp_path / "missing.obo", "https://go.example/x", 30)
