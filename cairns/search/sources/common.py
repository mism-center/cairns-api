from __future__ import annotations

from typing import Any, Optional

from search.records import Term


def blank_to_none(value: Any) -> Optional[str]:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


class TermCollector:
    """Collects terms per field, keeping the first label seen for each key."""

    def __init__(self) -> None:
        self._by_field: dict[str, dict[str, Term]] = {}

    def add(self, field: Optional[str], label: Any, curie: Optional[str] = None) -> None:
        label = blank_to_none(label)
        if not field or not label:
            return
        term = Term(label=label, curie=curie)
        self._by_field.setdefault(field, {}).setdefault(term.key, term)

    def fields(self) -> dict[str, list[Term]]:
        return {field: list(terms.values()) for field, terms in self._by_field.items()}
