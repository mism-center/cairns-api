"""IRI → Bioregistry-normalized CURIE, and which term field a CURIE belongs in."""
from __future__ import annotations

import re
from typing import Optional

import bioregistry

# Bioregistry's own IRI parser mis-parses some identifiers.org prefixes (e.g. kisao → "idot:kisao/…"),
# so identifiers.org IRIs are split here and only the resulting CURIE is normalized.
_IDENTIFIERS_ORG = re.compile(r"^https?://identifiers\.org/([^/:]+)[/:](.+)$", re.IGNORECASE)

TERM_FIELD_BY_PREFIX = {
    "ncbitaxon": "organisms",
    "go": "biological_processes",
    "chebi": "molecular_entities",
    "uniprot": "proteins_genes",
    "ensembl": "proteins_genes",
    "ncbigene": "proteins_genes",
    "hgnc": "proteins_genes",
    "doid": "health_conditions",
    "mondo": "health_conditions",
    "hp": "health_conditions",
    "mamo": "model_class",
    "edam.topic": "topics",
}


def curie_from_iri(iri: Optional[str]) -> Optional[str]:
    iri = (iri or "").strip()
    if not iri:
        return None
    match = _IDENTIFIERS_ORG.match(iri)
    if match:
        curie = bioregistry.normalize_curie(f"{match.group(1)}:{match.group(2)}")
    else:
        curie = bioregistry.curie_from_iri(iri)
        curie = bioregistry.normalize_curie(curie) if curie else None
    return curie if curie and bioregistry.is_valid_curie(curie) else None


def term_field(curie: str) -> Optional[str]:
    return TERM_FIELD_BY_PREFIX.get(curie.split(":", 1)[0])
