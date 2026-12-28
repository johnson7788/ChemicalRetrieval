"""Shared response types for all retrieval modes."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


class InvalidQueryError(ValueError):
    """Raised when a query cannot be parsed for the requested mode."""


@dataclass
class RetrievalHit:
    entity_id: str
    match_type: str
    score: float | None
    entity: dict[str, Any]
    vector: list[float] | None = None
    sources: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class SearchResponse:
    query: str
    mode: str
    results: list[RetrievalHit] = field(default_factory=list)
    errors: list[dict[str, str]] = field(default_factory=list)
    query_standardized: str | None = None

    @property
    def ok(self) -> bool:
        return not self.errors

    def to_dict(self) -> dict[str, Any]:
        return {
            "query": self.query,
            "mode": self.mode,
            "query_standardized": self.query_standardized,
            "results": [hit.to_dict() for hit in self.results],
            "errors": list(self.errors),
        }
