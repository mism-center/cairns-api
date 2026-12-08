"""The search record: one flat entry per indexed resource, whatever catalog it comes from."""
from __future__ import annotations

from datetime import date, datetime
from typing import Literal, Optional

from pydantic import BaseModel, Field


class Term(BaseModel):
    label: str
    curie: Optional[str] = None

    @property
    def key(self) -> str:
        return self.curie or self.label


class Author(BaseModel):
    name: str
    orcid: Optional[str] = None
    affiliation: Optional[str] = None
    role: Optional[str] = None


class Publication(BaseModel):
    title: Optional[str] = None
    doi: Optional[str] = None
    pmid: Optional[str] = None
    url: Optional[str] = None


class MdscFields(BaseModel):
    execution_type: Optional[str] = None
    env_build_status: Optional[str] = None
    image_review_status: Optional[str] = None
    runnable: Optional[bool] = None


class SearchRecord(BaseModel):
    id: str = Field(pattern=r"^[^:]+:.+$", description="<catalog>:<id in that catalog>")
    catalogs: list[str] = Field(min_length=1)
    resource_type: Literal["model", "dataset", "tool"]
    url: Optional[str] = None
    alternate_ids: list[str] = []
    name: str
    short_description: Optional[str] = None
    description: Optional[str] = None
    version: Optional[str] = None
    license: Optional[str] = None
    authors: list[Author] = []
    publications: list[Publication] = []
    source_repository: Optional[str] = None
    source_identifier: Optional[str] = None
    source_url: Optional[str] = None
    source_revision: Optional[str] = None
    mdsc: Optional[MdscFields] = None
    languages: list[str] = []
    format_tags: list[str] = []
    size_bytes: Optional[int] = None
    organisms: list[Term] = []
    topics: list[Term] = []
    infectious_agents: list[Term] = []
    health_conditions: list[Term] = []
    biological_processes: list[Term] = []
    molecular_entities: list[Term] = []
    proteins_genes: list[Term] = []
    model_class: list[Term] = []
    formalism: list[Term] = []
    model_scales: list[str] = []
    determinism: Optional[str] = None
    time_dynamics: Optional[str] = None
    spatial: Optional[str] = None
    multiscale: Optional[bool] = None
    date_published: Optional[date] = None
    created_at: Optional[datetime] = None
    updated_at: Optional[datetime] = None

    @property
    def catalog(self) -> str:
        return self.id.split(":", 1)[0]

    @property
    def replaces(self) -> Optional[str]:
        """The id of the record this one replaces, per the source_repository:source_identifier rule."""
        if self.source_repository and self.source_identifier:
            target = f"{self.source_repository}:{self.source_identifier}"
            if target != self.id:
                return target
        return None


TERM_FIELDS = (
    "organisms",
    "topics",
    "infectious_agents",
    "health_conditions",
    "biological_processes",
    "molecular_entities",
    "proteins_genes",
    "model_class",
    "formalism",
)
STRING_LIST_FIELDS = ("catalogs", "format_tags", "model_scales")
BOOL_FIELDS = ("mdsc.runnable",)
FACET_FIELDS = ("resource_type", *STRING_LIST_FIELDS, *BOOL_FIELDS, *TERM_FIELDS)
RANGE_FIELDS = ("created_at",)


def facet_values(record: SearchRecord) -> list[tuple[str, str, str]]:
    """(field, key, label) for every filterable value on the record. Booleans are keyed "true"/"false"."""
    values: list[tuple[str, str, str]] = [("resource_type", record.resource_type, record.resource_type)]
    for field in STRING_LIST_FIELDS:
        values.extend((field, v, v) for v in getattr(record, field) if v)
    if record.mdsc is not None and record.mdsc.runnable is not None:
        flag = "true" if record.mdsc.runnable else "false"
        values.append(("mdsc.runnable", flag, flag))
    for field in TERM_FIELDS:
        values.extend((field, t.key, t.label) for t in getattr(record, field) if t.key)
    return values
