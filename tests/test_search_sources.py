from __future__ import annotations

import json
import logging
from datetime import date, datetime, timezone
from pathlib import Path

import pytest
import requests

from search.curies import curie_from_iri, term_field
from search.ontologies import GeneOntology
from search.sources import biomodels, mdsc, tooldb
from search.store import SearchStore
from search.sync import CatalogSync, catalog_sources

REPO = Path(__file__).resolve().parents[1]

GO_OBO = """format-version: 1.2
ontology: go

[Term]
id: GO:0019226
name: transmission of nerve impulse
namespace: biological_process
alt_id: GO:0099999

[Term]
id: GO:0005634
name: nucleus
namespace: cellular_component

[Term]
id: GO:0016301
name: kinase activity
namespace: molecular_function

[Term]
id: GO:0044237
name: obsolete cellular metabolic process
namespace: biological_process
is_obsolete: true
replaced_by: GO:0008152

[Term]
id: GO:0008152
name: metabolic process
namespace: biological_process

[Term]
id: GO:0019933
name: obsolete cAMP-mediated signaling
namespace: biological_process
is_obsolete: true

[Typedef]
id: part_of
name: part of
namespace: external
"""


@pytest.fixture(scope="module")
def go(tmp_path_factory) -> GeneOntology:
    path = tmp_path_factory.mktemp("go") / "go-basic.obo"
    path.write_text(GO_OBO, encoding="utf-8")
    return GeneOntology.from_obo(path)


def test_gene_ontology_reads_terms_and_merged_ids(go):
    assert len(go) == 6
    assert go.resolve("go:0005634").namespace == "cellular_component"
    assert go.resolve("go:0099999").curie == "go:0019226"
    assert go.resolve("go:0000000") is None


def test_obsolete_go_terms_follow_their_replacement_or_lose_the_prefix(go):
    assert (go.resolve("go:0044237").curie, go.resolve("go:0044237").label) == ("go:0008152", "metabolic process")
    assert (go.resolve("go:0019933").curie, go.resolve("go:0019933").label) == ("go:0019933", "cAMP-mediated signaling")


@pytest.mark.parametrize(
    "iri, curie",
    [
        ("http://identifiers.org/taxonomy/7787", "ncbitaxon:7787"),
        ("http://purl.obolibrary.org/obo/NCBITaxon_562", "ncbitaxon:562"),
        ("http://identifiers.org/go/GO:0019226", "go:0019226"),
        ("https://identifiers.org/CHEBI:24867", "chebi:24867"),
        ("http://identifiers.org/mamo/MAMO_0000046", "mamo:0000046"),
        ("http://identifiers.org/mondo/MONDO:0005015", "mondo:0005015"),
        ("http://identifiers.org/kisao/KISAO_0000019", "biomodels.kisao:0000019"),
        ("https://identifiers.org/doi:10.1126/scisignal.aaz1482", "doi:10.1126/scisignal.aaz1482"),
        ("http://edamontology.org/topic_0622", "edam.topic:0622"),
        ("https://identifiers.org/mamo/MAMO_OTHER", None),
        ("http://identifiers.org/taxonomy/", None),
        ("http://identifiers.org/taxonomy/562/", None),
        ("not an iri", None),
        ("", None),
        (None, None),
    ],
)
def test_curie_from_iri(iri, curie):
    assert curie_from_iri(iri) == curie


def test_term_field_by_prefix():
    assert term_field("ncbitaxon:562") == "organisms"
    assert term_field("edam.topic:0622") == "topics"
    assert term_field("pubmed:8983160") is None


BIOMD1 = {
    "submissionId": "MODEL6613849442",
    "publicationId": "BIOMD0000000001",
    "name": "Edelstein1996 - EPSP ACh event",
    "description": '<notes><body><div class="dc:description"><p>Model of a nicotinic Excitatory '
    "Post-Synaptic Potential in a  Torpedo electric organ &amp; more.</p></div></body></notes>",
    "format": {"name": "SBML", "identifier": "SBML", "version": "L2V4"},
    "curationStatus": "CURATED",
    "firstPublished": 1725284838,
    "modellingApproach": {
        "accession": "MAMO_0000046",
        "name": "ordinary differential equation model",
        "resource": "http://identifiers.org/mamo/MAMO_0000046",
    },
    "modelLevelAnnotations": [
        {"qualifier": "bqmodel:isDescribedBy", "uri": "http://identifiers.org/pubmed/8983160"},
        {"qualifier": "bqbiol:hasTaxon", "uri": "http://identifiers.org/taxonomy/7787", "name": "Tetronarce californica"},
        {"qualifier": "bqbiol:isVersionOf", "uri": "http://identifiers.org/go/GO:0019226", "name": "transmission of nerve impulse"},
        {"qualifier": "bqbiol:hasProperty", "uri": "http://identifiers.org/mamo/MAMO_0000046", "name": "Ordinary differential equation model"},
        {"qualifier": "bqbiol:hasProperty", "uri": "http://identifiers.org/pw/PW:0000718"},
        {"qualifier": "bqmodel:is", "uri": "http://identifiers.org/biomodels.db/BIOMD0000000001"},
    ],
    "publication": {
        "type": "PubMed ID",
        "accession": "8983160",
        "link": "http://identifiers.org/pubmed/8983160",
        "title": "A kinetic mechanism for nicotinic acetylcholine receptors based on multiple allosteric transitions.",
    },
    "contributors": {
        "Curator": [{"name": "Cora Curator", "orcid": "0000-0000-0000-0002"}],
        "Modeller": [{"name": "Mo Délleur", "affiliation": "Example Institute", "orcid": "0000-0000-0000-0001"}],
    },
    "history": {
        "revisions": [
            {"version": 4, "submitted": 1724264661},
            {"version": 1, "submitted": 1126617530},
        ]
    },
}


def test_biomodels_record_identity_and_text(go):
    record = biomodels.to_search_record(BIOMD1, go)
    assert record.id == "biomodels:MODEL6613849442"
    assert record.alternate_ids == ["biomodels:BIOMD0000000001"]
    assert record.catalogs == ["biomodels"]
    assert record.url == "https://www.biomodels.org/BIOMD0000000001"
    assert record.description == (
        "Model of a nicotinic Excitatory Post-Synaptic Potential in a Torpedo electric organ & more."
    )
    assert record.languages == ["SBML"]
    assert record.version == "4"


def test_biomodels_annotations_become_terms_by_prefix(go):
    record = biomodels.to_search_record(BIOMD1, go)
    assert [(t.label, t.curie) for t in record.organisms] == [("Tetronarce californica", "ncbitaxon:7787")]
    assert [(t.label, t.curie) for t in record.biological_processes] == [("transmission of nerve impulse", "go:0019226")]
    assert [(t.label, t.curie) for t in record.model_class] == [("ordinary differential equation model", "mamo:0000046")]
    assert record.topics == record.molecular_entities == record.formalism == []


def test_biomodels_keeps_only_biological_process_go_terms_under_go_labels(go):
    annotations = [
        {"uri": "http://identifiers.org/go/GO:0005634", "name": "nucleus"},
        {"uri": "http://identifiers.org/go/GO:0016301", "name": "kinase activity"},
        {"uri": "http://identifiers.org/go/GO:0099999", "name": "Nerve Impulse (old id)"},
        {"uri": "http://identifiers.org/go/GO:0000000", "name": "not in GO"},
    ]
    record = biomodels.to_search_record({**BIOMD1, "modelLevelAnnotations": annotations}, go)
    assert [(t.label, t.curie) for t in record.biological_processes] == [("transmission of nerve impulse", "go:0019226")]


def test_biomodels_people_publications_and_dates(go):
    record = biomodels.to_search_record(BIOMD1, go)
    assert [(a.name, a.orcid, a.affiliation, a.role) for a in record.authors] == [
        ("Mo Délleur", "0000-0000-0000-0001", "Example Institute", "modeller")
    ]
    [pub] = record.publications
    assert (pub.pmid, pub.doi, pub.url) == ("8983160", None, "http://identifiers.org/pubmed/8983160")
    assert record.created_at == datetime.fromtimestamp(1126617530, tz=timezone.utc)
    assert record.updated_at == datetime.fromtimestamp(1724264661, tz=timezone.utc)
    assert record.date_published == date(2005, 9, 13)


UNRELEASED = {
    "submissionId": "MODEL2602050001",
    "name": "MODEL2602050001",
    "description": "A model with this identifier has been submitted to BioModels, but has not yet been published.",
    "format": {"name": "SBML"},
}


def test_biomodels_unreleased_stub_is_rejected(go):
    assert biomodels.is_released(BIOMD1)
    assert not biomodels.is_released(UNRELEASED)
    with pytest.raises(ValueError):
        biomodels.to_search_record(UNRELEASED, go)


def test_biomodels_non_curated_model_has_no_alternate_id(go):
    model = {
        "submissionId": "MODEL2204280001",
        "publicationId": None,
        "curationStatus": "NON_CURATED",
        "name": "Human1",
        "publication": {"type": "DOI", "accession": "10.1126/scisignal.aaz1482", "title": "An atlas of human metabolism."},
    }
    record = biomodels.to_search_record(model, go)
    assert record.alternate_ids == []
    assert record.url == "https://www.biomodels.org/MODEL2204280001"
    assert record.publications[0].doi == "10.1126/scisignal.aaz1482"
    assert record.created_at is None and record.version is None


def test_tooldb_demo_record():
    demo = json.loads((REPO / "examples" / "tooldb_demo.json").read_text(encoding="utf-8"))
    record = tooldb.to_search_record(next(t for t in demo if t["_id"] == "biotools_chopchop"))
    assert record.id == "tooldb:biotools_chopchop"
    assert record.resource_type == "tool"
    assert record.url == "https://bio.tools/chopchop"
    assert record.languages == ["Python"]
    assert ("Genomics", "edam.topic:0622") in [(t.label, t.curie) for t in record.topics]


def test_every_tooldb_demo_record_converts():
    demo = json.loads((REPO / "examples" / "tooldb_demo.json").read_text(encoding="utf-8"))
    records = [tooldb.to_search_record(t) for t in demo]
    assert len({r.id for r in records}) == len(demo)


NDE_TOOL = {
    "@type": "ComputationalTool",
    "_id": "biotools_exampletool",
    "identifier": "exampletool",
    "name": "ExampleTool",
    "url": "https://bio.tools/exampletool",
    "author": [
        {"@type": "Person", "name": "Ana Author", "email": "ana@example.org", "url": "https://orcid.org/0000-0000-0000-000X"},
        {"@type": "Person", "name": "Ben Builder"},
        {"@type": "Organization", "name": "Example Institute"},
    ],
    "softwareVersion": ["1", "2", "3"],
    "license": "Apache-2.0",
    "datePublished": "2016-03-11",
    "dateModified": "2023-08-03",
}


def test_tooldb_nde_people_version_and_dates():
    record = tooldb.to_search_record(NDE_TOOL)
    assert [(a.name, a.orcid, a.role) for a in record.authors] == [
        ("Ana Author", "0000-0000-0000-000X", "author"),
        ("Ben Builder", None, "author"),
    ]
    assert record.version == "3"
    assert record.license == "Apache-2.0"
    assert record.date_published == date(2016, 3, 11)
    assert record.created_at == datetime(2016, 3, 11, tzinfo=timezone.utc)
    assert record.updated_at == datetime(2023, 8, 3, tzinfo=timezone.utc)
    assert "ana@example.org" not in record.model_dump_json()


def test_tooldb_bad_dates_become_null():
    record = tooldb.to_search_record({**NDE_TOOL, "datePublished": "not a date", "dateModified": None})
    assert record.created_at is None and record.date_published is None and record.updated_at is None


def test_tooldb_citations_become_publications():
    record = tooldb.to_search_record(
        {"_id": "x", "name": "X", "citation": [{"doi": "10.1/abc", "name": "Paper"}, {"abstract": "no ids"}]}
    )
    assert [(p.title, p.doi) for p in record.publications] == [("Paper", "10.1/abc")]


FEED_URL = "https://mdsc.example.org/api/v1/search-records"
FEED_RECORD = {
    "id": "mdsc:5fcc2140-b6e8-44cf-935a-bc2ab809c659",
    "catalogs": ["mdsc"],
    "resource_type": "model",
    "url": "https://mdsc.example.org/models/5fcc2140-b6e8-44cf-935a-bc2ab809c659",
    "name": "viva-munk",
    "mdsc": {"runnable": True},
    "organisms": [{"label": "Escherichia coli", "curie": "ncbitaxon:562"}],
}


class _FakeResponse:
    def __init__(self, status_code, body=None, headers=None):
        self.status_code = status_code
        self._body = body
        self.headers = requests.structures.CaseInsensitiveDict(headers or {})

    def json(self):
        return self._body


class _FakeFeed:
    def __init__(self, body, etag='"v1"', status=200):
        self.body, self.etag, self.status = body, etag, status
        self.sent: list[dict] = []

    def __call__(self, url, headers, timeout):
        assert url == FEED_URL
        self.sent.append(dict(headers))
        if self.status != 200:
            return _FakeResponse(self.status)
        if self.etag and headers.get("If-None-Match") == self.etag:
            return _FakeResponse(304)
        return _FakeResponse(200, self.body, {"ETag": self.etag} if self.etag else {})


@pytest.fixture
def feed(monkeypatch):
    def serve(body, **kwargs) -> _FakeFeed:
        fake = _FakeFeed(body, **kwargs)
        monkeypatch.setattr(mdsc.requests, "get", fake)
        return fake

    return serve


def mdsc_source() -> mdsc.MdscSource:
    return mdsc.MdscSource("https://mdsc.example.org/api/v1/")


def mdsc_sync(tmp_path, source) -> tuple[SearchStore, CatalogSync]:
    store = SearchStore(tmp_path / "search.sqlite")
    return store, CatalogSync(store, catalog_sources(None, [source]), interval_seconds=60)


def test_mdsc_200_returns_the_etag_and_load_uses_the_kept_body(feed):
    fake = feed([FEED_RECORD])
    source = mdsc_source()
    assert source.signature() == '"v1"'
    [record] = source.load()
    assert record.id == FEED_RECORD["id"]
    assert record.mdsc.runnable is True
    assert [(t.label, t.curie) for t in record.organisms] == [("Escherichia coli", "ncbitaxon:562")]
    assert fake.sent == [{"Accept": "application/json"}]


def test_mdsc_304_returns_the_last_etag_and_a_change_returns_the_new_one(feed):
    fake = feed([FEED_RECORD])
    source = mdsc_source()
    source.signature()
    source.load()

    assert source.signature() == '"v1"'
    assert fake.sent[-1]["If-None-Match"] == '"v1"'

    fake.body, fake.etag = [{**FEED_RECORD, "name": "renamed"}], '"v2"'
    assert source.signature() == '"v2"'
    assert fake.sent[-1]["If-None-Match"] == '"v1"'
    assert [r.name for r in source.load()] == ["renamed"]


def test_mdsc_without_an_etag_always_loads(feed):
    fake = feed([FEED_RECORD], etag=None)
    source = mdsc_source()
    assert source.signature() is None
    assert [r.id for r in source.load()] == [FEED_RECORD["id"]]
    source.signature()
    assert "If-None-Match" not in fake.sent[-1]


def test_mdsc_load_without_a_kept_body_fetches_unconditionally(feed):
    fake = feed([FEED_RECORD])
    assert [r.id for r in mdsc_source().load()] == [FEED_RECORD["id"]]

    source = mdsc_source()
    source.signature()
    source.load()
    source.signature()
    assert [r.id for r in source.load()] == [FEED_RECORD["id"]]
    assert "If-None-Match" not in fake.sent[-1]


def test_mdsc_skips_invalid_records_with_one_warning(feed, caplog):
    feed([FEED_RECORD, {"id": "mdsc:bad"}, "not a record"])
    source = mdsc_source()
    source.signature()
    with caplog.at_level(logging.WARNING, logger=mdsc.__name__):
        assert [r.id for r in source.load()] == [FEED_RECORD["id"]]
    assert len(caplog.records) == 1
    assert "skipping 2 invalid records" in caplog.text


def test_mdsc_with_no_valid_record_fails_and_keeps_the_catalog(feed, tmp_path):
    fake = feed([FEED_RECORD])
    store, sync = mdsc_sync(tmp_path, mdsc_source())
    sync.run_once()

    fake.body, fake.etag = [{"id": "mdsc:bad"}, {"id": "mdsc:worse"}], '"v2"'
    sync.run_once()
    assert store.catalog_signature("mdsc") == '"v1"'
    assert store.has_records()
    assert sync.describe()["mdsc"].startswith("failing")
    assert "ValueError" in sync.describe()["mdsc"]


def test_mdsc_empty_feed_empties_the_catalog(feed, tmp_path):
    fake = feed([FEED_RECORD])
    store, sync = mdsc_sync(tmp_path, mdsc_source())
    sync.run_once()
    assert store.has_records()

    fake.body, fake.etag = [], '"v2"'
    sync.run_once()
    assert not store.has_records()
    assert sync.describe()["mdsc"].startswith("ok")


@pytest.mark.parametrize("status", [204, 404, 500])
def test_mdsc_error_status_raises(feed, status):
    feed([FEED_RECORD], status=status)
    with pytest.raises(requests.HTTPError):
        mdsc_source().signature()
    with pytest.raises(requests.HTTPError):
        mdsc_source().load()


def test_mdsc_body_that_is_not_an_array_raises(feed):
    feed({"results": [FEED_RECORD]})
    with pytest.raises(ValueError):
        mdsc_source().signature()


def test_mdsc_unchanged_etag_skips_the_reload(feed, tmp_path):
    fake = feed([FEED_RECORD])
    source = mdsc_source()
    loads = []
    load = source.load

    def counting_load():
        loads.append(1)
        return load()

    source.load = counting_load
    store, sync = mdsc_sync(tmp_path, source)
    sync.run_once()
    sync.run_once()
    assert len(loads) == 1
    assert [headers.get("If-None-Match") for headers in fake.sent] == [None, '"v1"']
    assert store.catalog_signature("mdsc") == '"v1"'
    assert sync.describe()["mdsc"].startswith("ok")
