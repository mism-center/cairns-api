"""Gene Ontology lookup from an OBO file (e.g. go-basic.obo): each term's namespace and preferred label."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

BIOLOGICAL_PROCESS = "biological_process"


@dataclass(frozen=True)
class GoTerm:
    curie: str
    namespace: str
    label: str


def _curie(go_id: str) -> str:
    return "go:" + go_id.strip().split(":", 1)[-1]


class GeneOntology:
    def __init__(self, terms: dict[str, GoTerm], alt_ids: dict[str, str]):
        self._terms = terms
        self._alt_ids = alt_ids

    def __len__(self) -> int:
        return len(self._terms)

    @classmethod
    def from_obo(cls, path: str | Path) -> "GeneOntology":
        terms: dict[str, GoTerm] = {}
        alt_ids: dict[str, str] = {}

        def flush(stanza: Optional[dict]) -> None:
            if stanza and {"id", "name", "namespace"} <= stanza.keys():
                curie = _curie(stanza["id"])
                terms[curie] = GoTerm(curie, stanza["namespace"], stanza["name"])
                for alt in stanza.get("alt_ids", []):
                    alt_ids[_curie(alt)] = curie

        stanza: Optional[dict] = None
        with open(path, encoding="utf-8") as stream:
            for raw in stream:
                line = raw.strip()
                if line.startswith("["):
                    flush(stanza)
                    stanza = {} if line == "[Term]" else None
                    continue
                if stanza is None or ": " not in line:
                    continue
                key, value = line.split(": ", 1)
                if key == "alt_id":
                    stanza.setdefault("alt_ids", []).append(value)
                elif key in ("id", "name", "namespace"):
                    stanza.setdefault(key, value.strip())
        flush(stanza)
        if not terms:
            raise ValueError(f"no GO terms found in {path}")
        return cls(terms, alt_ids)

    def resolve(self, curie: str) -> Optional[GoTerm]:
        """The term for a go: CURIE, following merged (alt_id) ids to the current term."""
        key = curie.lower()
        return self._terms.get(self._alt_ids.get(key, key))
