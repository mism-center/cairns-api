"""ToolDB catalog record (schema.org ComputationalTool) → SearchRecord."""
from __future__ import annotations

import re
from datetime import datetime, timezone
from typing import Any, Optional

from search.curies import curie_from_iri
from search.records import Author, Publication, SearchRecord
from search.sources.common import TermCollector, blank_to_none

_ORCID = re.compile(r"(\d{4}-\d{4}-\d{4}-\d{3}[\dX])$")
_VERSION_CHUNK = re.compile(r"\d+|\D+")


def _as_list(value: Any) -> list:
    if value is None:
        return []
    return value if isinstance(value, list) else [value]


def _text(value: Any) -> Optional[str]:
    if isinstance(value, dict):
        return blank_to_none(value.get("name") or value.get("url") or value.get("@id"))
    if isinstance(value, (str, int, float)) and not isinstance(value, bool):
        return blank_to_none(value)
    return None


def _publications(tool: dict) -> list[Publication]:
    publications = []
    for citation in _as_list(tool.get("citation")):
        if not isinstance(citation, dict):
            continue
        publication = Publication(
            title=_text(citation.get("name") or citation.get("title")),
            doi=_text(citation.get("doi")),
            pmid=_text(citation.get("pmid")),
            url=_text(citation.get("url")),
        )
        if publication.title or publication.doi or publication.pmid:
            publications.append(publication)
    return publications


def _authors(tool: dict) -> list[Author]:
    authors = []
    for person in _as_list(tool.get("author")):
        if not isinstance(person, dict) or person.get("@type") != "Person" or not blank_to_none(person.get("name")):
            continue
        orcid = _ORCID.search(str(person.get("url") or ""))
        authors.append(Author(name=person["name"].strip(), orcid=orcid.group(1) if orcid else None, role="author"))
    return authors


def _version_key(version: str) -> tuple:
    return tuple(
        (0, int(chunk)) if chunk.isdecimal() else (1, chunk.lower())
        for chunk in _VERSION_CHUNK.findall(version)
    )


def _timestamp(value: Any) -> Optional[datetime]:
    text = blank_to_none(value)
    if not text:
        return None
    try:
        parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)


def to_search_record(tool: dict) -> SearchRecord:
    tool_id = _text(tool.get("_id")) or _text(tool.get("identifier")) or _text(tool.get("name"))
    if not tool_id:
        raise ValueError("ToolDB record has no _id, identifier or name")

    terms = TermCollector()
    for topic in _as_list(tool.get("topicCategory")):
        if isinstance(topic, dict):
            terms.add("topics", topic.get("name"), curie_from_iri(topic.get("url")))
        else:
            terms.add("topics", topic)

    versions = [v for v in (_text(v) for v in _as_list(tool.get("softwareVersion"))) if v]
    published = _timestamp(tool.get("datePublished"))
    return SearchRecord(
        id=f"tooldb:{tool_id}",
        catalogs=["tooldb"],
        resource_type="tool",
        url=_text(tool.get("url")),
        name=_text(tool.get("name")) or tool_id,
        description=_text(tool.get("description")),
        version=max(versions, key=_version_key) if versions else None,
        license=_text(tool.get("license")),
        authors=_authors(tool),
        publications=_publications(tool),
        languages=[t for t in (_text(v) for v in _as_list(tool.get("programmingLanguage"))) if t],
        date_published=published.date() if published else None,
        created_at=published,
        updated_at=_timestamp(tool.get("dateModified")),
        **terms.fields(),
    )
