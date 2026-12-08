"""ToolDB catalog record (schema.org ComputationalTool) → SearchRecord."""
from __future__ import annotations

from typing import Any, Optional

from search.curies import curie_from_iri
from search.records import Publication, SearchRecord
from search.sources.common import TermCollector, blank_to_none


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

    return SearchRecord(
        id=f"tooldb:{tool_id}",
        catalogs=["tooldb"],
        resource_type="tool",
        url=_text(tool.get("url")),
        name=_text(tool.get("name")) or tool_id,
        description=_text(tool.get("description")),
        license=_text(tool.get("license")),
        publications=_publications(tool),
        languages=[t for t in (_text(v) for v in _as_list(tool.get("programmingLanguage"))) if t],
        **terms.fields(),
    )
