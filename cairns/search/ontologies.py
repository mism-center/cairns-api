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
    def __init__(self, terms: dict[str, GoTerm], alt_ids: dict[str, str], replaced_by: dict[str, str]):
        self._terms = terms
        self._alt_ids = alt_ids
        self._replaced_by = replaced_by

    def __len__(self) -> int:
        return len(self._terms)

    @classmethod
    def from_obo(cls, path: str | Path) -> "GeneOntology":
        terms: dict[str, GoTerm] = {}
        alt_ids: dict[str, str] = {}
        replaced_by: dict[str, str] = {}

        def flush(stanza: Optional[dict]) -> None:
            if stanza and {"id", "name", "namespace"} <= stanza.keys():
                curie = _curie(stanza["id"])
                label = stanza["name"]
                if stanza.get("is_obsolete") == "true":
                    label = label.removeprefix("obsolete ")
                    if stanza.get("replaced_by"):
                        replaced_by[curie] = _curie(stanza["replaced_by"])
                terms[curie] = GoTerm(curie, stanza["namespace"], label)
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
                elif key in ("id", "name", "namespace", "is_obsolete", "replaced_by"):
                    stanza.setdefault(key, value.strip())
        flush(stanza)
        if not terms:
            raise ValueError(f"no GO terms found in {path}")
        return cls(terms, alt_ids, replaced_by)

    def resolve(self, curie: str) -> Optional[GoTerm]:
        """The current term for a go: CURIE, following merged ids (alt_id) and obsolete terms' replaced_by.

        An obsolete term with no replacement resolves to itself, labelled without GO's "obsolete " prefix.
        """
        key = self._alt_ids.get(curie.lower(), curie.lower())
        for _ in range(5):
            successor = self._replaced_by.get(key)
            if successor is None:
                break
            key = self._alt_ids.get(successor, successor)
        return self._terms.get(key)
