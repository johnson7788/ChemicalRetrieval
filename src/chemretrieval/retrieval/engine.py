"""Single entry point returning ranked hits with type, provenance and vectors."""

from __future__ import annotations

from typing import Any, Iterable

from ..dataset import Dataset
from ..normalize import InvalidStructureError, standardize_smiles
from .base import InvalidQueryError, RetrievalHit, SearchResponse
from .indexes import ExactIndex, SimilarityIndex, SubstructureIndex

SEARCH_MODES = ("exact", "substructure", "similarity")


class ChemRetrievalEngine:
    """Unified chemical search over one dataset.

    Exact structure, substructure and semantic similarity remain separate
    questions. They share the response schema, not a single score.
    """

    def __init__(self, dataset: Dataset):
        self.dataset = dataset
        self.exact = ExactIndex(dataset.entities)
        self.substructure = SubstructureIndex(dataset.entities)
        self.similarity = SimilarityIndex(dataset.entities)
        self._sources: dict[str, list[str]] = {}
        for entity in dataset.entities:
            sources = set()
            if entity.source:
                sources.add(entity.source)
            for mod in dataset.modalities:
                if mod.entity_id == entity.entity_id and mod.source:
                    sources.add(mod.source)
            self._sources[entity.entity_id] = sorted(sources)

    def _finish(
        self,
        hits: list[RetrievalHit],
        *,
        top_k: int,
        include_vectors: bool,
    ) -> list[RetrievalHit]:
        for hit in hits[:top_k]:
            hit.sources = list(self._sources.get(hit.entity_id, []))
            if include_vectors:
                hit.vector = self.similarity.vector_for(hit.entity_id)
            else:
                hit.vector = None
        return hits[:top_k]

    def search(
        self,
        query: str,
        *,
        mode: str = "exact",
        top_k: int = 10,
        query_kind: str = "smarts",
        use_chirality: bool = False,
        exclude_entity_ids: Iterable[str] | None = None,
        include_vectors: bool = True,
    ) -> SearchResponse:
        """Search and always return the unified response schema.

        Invalid queries are reported in ``errors``, never as silently empty hits.
        """

        mode = mode.lower()
        excluded = set(exclude_entity_ids or ())
        response = SearchResponse(query=query, mode=mode)
        if top_k < 1:
            response.errors.append(
                {"code": "INVALID_TOP_K", "message": "top_k must be >= 1"}
            )
            return response
        if mode not in SEARCH_MODES:
            response.errors.append(
                {
                    "code": "INVALID_MODE",
                    "message": f"mode must be one of {SEARCH_MODES}; got {mode!r}",
                }
            )
            return response
        if not isinstance(query, str):
            response.errors.append(
                {"code": "INVALID_QUERY", "message": "query must be a string"}
            )
            return response
        try:
            if mode == "exact":
                hits = self.exact.search(query)
                response.query_standardized = standardize_smiles(query)
            elif mode == "substructure":
                hits = self.substructure.search(
                    query, query_kind=query_kind, use_chirality=use_chirality
                )
                response.query_standardized = query
            else:
                response.query_standardized = standardize_smiles(query)
                hits = self.similarity.search(
                    query, top_k=top_k, exclude_entity_ids=excluded
                )
        except (InvalidStructureError, InvalidQueryError) as exc:
            code = (
                "INVALID_SMARTS"
                if mode == "substructure" and query_kind == "smarts"
                else "INVALID_SMILES"
            )
            response.errors.append({"code": code, "message": str(exc)})
            return response
        hits = [h for h in hits if h.entity_id not in excluded]
        response.results = self._finish(
            hits, top_k=top_k, include_vectors=include_vectors
        )
        return response

    def search_exact(self, query: str, **kwargs: Any) -> SearchResponse:
        return self.search(query, mode="exact", **kwargs)

    def search_similar(
        self, query: str, *, top_k: int = 10, **kwargs: Any
    ) -> SearchResponse:
        return self.search(query, mode="similarity", top_k=top_k, **kwargs)

    def search_substructure(
        self, query: str, *, query_kind: str = "smarts", **kwargs: Any
    ) -> SearchResponse:
        return self.search(
            query, mode="substructure", query_kind=query_kind, **kwargs
        )

    def describe_entity(self, entity_id: str) -> dict[str, Any]:
        entity = self.exact.get(entity_id)
        if entity is None:
            return {"error": {"code": "ENTITY_NOT_FOUND", "message": entity_id}}
        return {
            "entity": entity.to_dict(),
            "modalities": [
                m.to_dict()
                for m in self.dataset.modalities
                if m.entity_id == entity_id
            ],
            "sources": self._sources.get(entity_id, []),
        }
