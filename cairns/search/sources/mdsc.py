"""MDSC public models (GET <api>/models) → SearchRecord.

The listing carries no env_build_status, so mdsc.runnable stays null.
"""
from __future__ import annotations

import logging
from typing import Any, Optional

import requests
from pydantic import ValidationError

from search.records import Author, MdscFields, Publication, SearchRecord, Term
from search.sources.common import blank_to_none

log = logging.getLogger(__name__)

CATALOG = "mdsc"
PAGE_SIZE = 100


def is_public(model: dict) -> bool:
    return model.get("registration_status") == "approved" and model.get("status") in (None, "active")


def _terms(values: Any) -> list[Term]:
    terms = []
    for value in values or []:
        if isinstance(value, dict):
            label = blank_to_none(value.get("label") or value.get("name"))
            curie = blank_to_none(value.get("curie"))
        else:
            label, curie = blank_to_none(value), None
        if label:
            terms.append(Term(label=label, curie=curie))
    return terms


def _authors(model: dict) -> list[Author]:
    return [
        Author(
            name=a["name"],
            orcid=blank_to_none(a.get("orcid")),
            affiliation=blank_to_none(a.get("affiliation")),
            role=blank_to_none(a.get("role")),
        )
        for a in model.get("authors") or []
        if isinstance(a, dict) and blank_to_none(a.get("name"))
    ]


def _publications(model: dict) -> list[Publication]:
    publications = []
    for p in model.get("publications") or []:
        if not isinstance(p, dict):
            continue
        publication = Publication(
            title=blank_to_none(p.get("title")),
            doi=blank_to_none(p.get("doi")),
            pmid=blank_to_none(p.get("pmid")),
            url=blank_to_none(p.get("url")),
        )
        if publication.title or publication.doi or publication.pmid:
            publications.append(publication)
    return publications


def to_search_record(model: dict, public_url: str) -> SearchRecord:
    model_id = str(model["id"])
    repository = blank_to_none(model.get("source_repository"))
    identifier = blank_to_none(model.get("source_identifier"))
    resource_type = model.get("resource_type")
    return SearchRecord(
        id=f"{CATALOG}:{model_id}",
        catalogs=[CATALOG] + ([repository] if repository and repository != CATALOG else []),
        resource_type=resource_type if resource_type in ("model", "dataset", "tool") else "model",
        url=f"{public_url.rstrip('/')}/models/{model_id}",
        alternate_ids=[f"{repository}:{identifier}"] if repository and identifier else [],
        name=blank_to_none(model.get("name")) or model_id,
        short_description=blank_to_none(model.get("short_description")),
        description=blank_to_none(model.get("description")),
        version=blank_to_none(model.get("version")),
        license=blank_to_none(model.get("license")),
        authors=_authors(model),
        publications=_publications(model),
        source_repository=repository,
        source_identifier=identifier,
        source_url=blank_to_none(model.get("source_url")),
        source_revision=blank_to_none(model.get("source_revision")),
        mdsc=MdscFields(
            execution_type=blank_to_none(model.get("execution_type")),
            env_build_status=blank_to_none(model.get("env_build_status")),
            image_review_status=blank_to_none(model.get("image_review_status")),
        ),
        languages=[v for v in (blank_to_none(x) for x in model.get("languages") or []) if v],
        format_tags=[v for v in (blank_to_none(x) for x in model.get("format_tags") or []) if v],
        size_bytes=model.get("size_bytes"),
        organisms=_terms(model.get("organisms")),
        model_scales=[v for v in (blank_to_none(x) for x in model.get("model_scales") or []) if v],
        date_published=model.get("date_published"),
        created_at=model.get("created_at"),
        updated_at=model.get("updated_at"),
    )


def fetch_models(api_url: str, timeout: float = 30) -> list[dict]:
    """Every model the listing returns. Raises rather than return a partial list."""
    models: list[dict] = []
    total: Optional[int] = None
    while total is None or len(models) < total:
        resp = requests.get(
            f"{api_url.rstrip('/')}/models",
            params={"limit": PAGE_SIZE, "offset": len(models)},
            headers={"Accept": "application/json"},
            timeout=timeout,
        )
        resp.raise_for_status()
        body = resp.json()
        total = int(body["total"])
        page = body.get("results") or []
        if not page:
            break
        models.extend(page)
    if len({m.get("id") for m in models}) != total:
        raise RuntimeError(f"MDSC listing returned {len(models)} models but reported total={total}")
    return models


class MdscSource:
    catalog = CATALOG

    def __init__(self, api_url: str, public_url: str):
        self.api_url = api_url
        self.public_url = public_url

    def signature(self) -> None:
        return None

    def load(self) -> list[SearchRecord]:
        records = []
        for model in fetch_models(self.api_url):
            if not is_public(model):
                continue
            try:
                records.append(to_search_record(model, self.public_url))
            except (KeyError, ValidationError) as exc:
                log.warning("skipping MDSC model %s: %s", model.get("id"), exc)
        return records
