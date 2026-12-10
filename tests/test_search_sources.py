from __future__ import annotations

import json
from datetime import date, datetime, timezone
from pathlib import Path

import pytest

from search.curies import curie_from_iri, term_field
from search.ontologies import GeneOntology
from search.sources import biomodels, mdsc, tooldb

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


MDSC_MODEL = {
    "id": "5fcc2140-b6e8-44cf-935a-bc2ab809c659",
    "name": "viva-munk",
    "description": "A composable framework for simulating populations of growing, dividing cells",
    "registration_status": "approved",
    "status": "active",
    "resource_type": "model",
    "version": "0.0.1",
    "license": "MIT",
    "authors": [{"name": "Jane Author", "orcid": "", "affiliation": "", "role": "author"}, {"name": ""}],
    "publications": [],
    "organisms": ["Escherichia coli"],
    "model_scales": ["cellular", "population"],
    "format_tags": [],
    "execution_type": "pip",
    "image_review_status": "not_applicable",
    "source_repository": "",
    "source_identifier": "",
    "created_at": "2026-10-13T14:23:49.193829Z",
    "updated_at": "2026-10-13T16:01:47Z",
    "date_published": None,
    "contact_email": "someone@example.org",
}


def test_mdsc_record():
    record = mdsc.to_search_record(MDSC_MODEL, "https://mdsc.example.org")
    assert record.id == "mdsc:5fcc2140-b6e8-44cf-935a-bc2ab809c659"
    assert record.catalogs == ["mdsc"]
    assert record.url == "https://mdsc.example.org/models/5fcc2140-b6e8-44cf-935a-bc2ab809c659"
    assert [(a.name, a.orcid, a.affiliation) for a in record.authors] == [("Jane Author", None, None)]
    assert [(t.label, t.curie) for t in record.organisms] == [("Escherichia coli", None)]
    assert record.model_scales == ["cellular", "population"]
    assert record.mdsc.model_dump() == {"runnable": None}
    assert record.source_repository is None and record.alternate_ids == []
    assert "contact_email" not in record.model_dump_json()


def test_mdsc_import_lists_upstream_catalog_and_replaces_it():
    model = {**MDSC_MODEL, "source_repository": "biomodels", "source_identifier": "MODEL6613849442"}
    record = mdsc.to_search_record(model, "https://mdsc.example.org")
    assert record.catalogs == ["mdsc", "biomodels"]
    assert record.alternate_ids == ["biomodels:MODEL6613849442"]
    assert record.replaces == "biomodels:MODEL6613849442"


@pytest.mark.parametrize(
    "overrides, public",
    [
        ({}, True),
        ({"status": None}, True),
        ({"registration_status": "pending"}, False),
        ({"status": "superseded"}, False),
    ],
)
def test_mdsc_only_public_models(overrides, public):
    assert mdsc.is_public({**MDSC_MODEL, **overrides}) is public


class _FakeResponse:
    def __init__(self, body):
        self._body = body

    def raise_for_status(self):
        pass

    def json(self):
        return self._body


def _fake_listing(models, total=None):
    def get(url, params, headers, timeout):
        offset, limit = params["offset"], params["limit"]
        return _FakeResponse({"total": len(models) if total is None else total, "results": models[offset : offset + limit]})

    return get


def test_mdsc_fetch_pages_through_the_listing(monkeypatch):
    models = [{**MDSC_MODEL, "id": f"m{i}"} for i in range(mdsc.PAGE_SIZE + 5)]
    monkeypatch.setattr(mdsc.requests, "get", _fake_listing(models))
    assert [m["id"] for m in mdsc.fetch_models("https://mdsc.example.org/api/v1")] == [m["id"] for m in models]


def test_mdsc_fetch_refuses_a_short_listing(monkeypatch):
    monkeypatch.setattr(mdsc.requests, "get", _fake_listing([MDSC_MODEL], total=2))
    with pytest.raises(RuntimeError):
        mdsc.fetch_models("https://mdsc.example.org/api/v1")


def test_mdsc_source_skips_private_and_malformed_models(monkeypatch):
    models = [
        MDSC_MODEL,
        {**MDSC_MODEL, "id": "pending", "registration_status": "pending"},
        {**MDSC_MODEL, "id": "bad", "created_at": "not a date"},
    ]
    monkeypatch.setattr(mdsc.requests, "get", _fake_listing(models))
    records = mdsc.MdscSource("https://mdsc.example.org/api/v1", "https://mdsc.example.org").load()
    assert [r.id for r in records] == ["mdsc:5fcc2140-b6e8-44cf-935a-bc2ab809c659"]


def test_mdsc_source_fails_when_no_public_model_converts(monkeypatch):
    models = [{**MDSC_MODEL, "id": f"bad{i}", "created_at": "not a date"} for i in range(2)]
    monkeypatch.setattr(mdsc.requests, "get", _fake_listing(models))
    with pytest.raises(RuntimeError):
        mdsc.MdscSource("https://mdsc.example.org/api/v1", "https://mdsc.example.org").load()


def test_mdsc_source_with_no_public_models_is_empty(monkeypatch):
    models = [{**MDSC_MODEL, "registration_status": "pending"}]
    monkeypatch.setattr(mdsc.requests, "get", _fake_listing(models))
    assert mdsc.MdscSource("https://mdsc.example.org/api/v1", "https://mdsc.example.org").load() == []
