"""BioModels model JSON (GET /biomodels/<id>?format=json) → SearchRecord."""
from __future__ import annotations

import html
import re
from datetime import datetime, timezone
from typing import Any, Optional

from search.curies import curie_from_iri, term_field
from search.records import Author, Publication, SearchRecord
from search.sources.common import TermCollector, blank_to_none

LANDING_URL = "https://www.ebi.ac.uk/biomodels/{}"


def _plain_text(markup: Any) -> Optional[str]:
    text = html.unescape(re.sub(r"<[^>]+>", " ", str(markup or "")))
    return blank_to_none(re.sub(r"\s+", " ", text))


def _from_epoch(value: Any) -> Optional[datetime]:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return datetime.fromtimestamp(value, tz=timezone.utc)
    return None


def _publications(model: dict) -> list[Publication]:
    pub = model.get("publication") or {}
    kind = str(pub.get("type") or "").lower()
    accession = blank_to_none(pub.get("accession"))
    publication = Publication(
        title=blank_to_none(pub.get("title")),
        pmid=accession if "pubmed" in kind else None,
        doi=accession if kind == "doi" else None,
        url=blank_to_none(pub.get("link")),
    )
    return [publication] if publication.title or publication.pmid or publication.doi else []


def _authors(model: dict) -> list[Author]:
    contributors = model.get("contributors") or {}
    return [
        Author(
            name=person["name"],
            orcid=blank_to_none(person.get("orcid")),
            affiliation=blank_to_none(person.get("affiliation")),
            role="modeller",
        )
        for person in contributors.get("Modeller") or []
        if isinstance(person, dict) and blank_to_none(person.get("name"))
    ]


def to_search_record(model: dict) -> SearchRecord:
    submission_id = model["submissionId"]
    publication_id = blank_to_none(model.get("publicationId"))

    terms = TermCollector()
    approach = model.get("modellingApproach") or {}
    for iri, label in [(approach.get("resource"), approach.get("name"))] + [
        (a.get("uri"), a.get("name")) for a in model.get("modelLevelAnnotations") or [] if isinstance(a, dict)
    ]:
        curie = curie_from_iri(iri)
        if curie:
            terms.add(term_field(curie), label, curie)

    revisions = sorted(
        (r for r in (model.get("history") or {}).get("revisions") or [] if isinstance(r, dict)),
        key=lambda r: r.get("version") or 0,
    )
    first_published = _from_epoch(model.get("firstPublished"))
    model_format = (model.get("format") or {}).get("name")

    return SearchRecord(
        id=f"biomodels:{submission_id}",
        catalogs=["biomodels"],
        resource_type="model",
        url=LANDING_URL.format(publication_id or submission_id),
        alternate_ids=[f"biomodels:{publication_id}"] if publication_id and publication_id != submission_id else [],
        name=blank_to_none(model.get("name")) or submission_id,
        description=_plain_text(model.get("description")),
        version=str(revisions[-1]["version"]) if revisions and revisions[-1].get("version") is not None else None,
        authors=_authors(model),
        publications=_publications(model),
        languages=[model_format] if model_format else [],
        date_published=first_published.date() if first_published else None,
        created_at=_from_epoch(revisions[0].get("submitted")) if revisions else None,
        updated_at=_from_epoch(revisions[-1].get("submitted")) if revisions else None,
        **terms.fields(),
    )
