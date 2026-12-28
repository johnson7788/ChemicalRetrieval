"""Exact, substructure, fingerprint-similarity and dense-vector indexes."""

from __future__ import annotations

import hashlib
from collections import defaultdict
from typing import Iterable, Sequence

import numpy as np
from rdkit import Chem

from ..fingerprints import MorganEncoder, tanimoto_matrix
from ..normalize import InvalidStructureError, smiles_hash, standardize_smiles
from ..schema import MoleculeEntity
from .base import InvalidQueryError, RetrievalHit


def _hit(
    entity: MoleculeEntity,
    *,
    match_type: str,
    score: float | None,
    vector: Sequence[float] | None = None,
) -> RetrievalHit:
    return RetrievalHit(
        entity_id=entity.entity_id,
        match_type=match_type,
        score=score,
        entity=entity.to_dict(),
        vector=list(vector) if vector is not None else None,
    )


class ExactIndex:
    """Standardize query, hash canonical SMILES, then verify the candidate."""

    match_type = "exact"

    def __init__(self, entities: Iterable[MoleculeEntity]):
        self._entities: dict[str, MoleculeEntity] = {}
        self._by_hash: dict[str, list[str]] = defaultdict(list)
        for entity in entities:
            if entity.entity_id in self._entities:
                raise ValueError(f"duplicate entity_id: {entity.entity_id}")
            self._entities[entity.entity_id] = entity
            # Index canonical SMILES produced by the same policy as queries.
            canonical = standardize_smiles(entity.canonical_smiles)
            self._by_hash[smiles_hash(canonical)].append(entity.entity_id)

    def search(self, query_smiles: str) -> list[RetrievalHit]:
        try:
            canonical = standardize_smiles(query_smiles)
        except InvalidStructureError as exc:
            raise InvalidQueryError(str(exc)) from exc
        candidates = self._by_hash.get(smiles_hash(canonical), [])
        hits: list[RetrievalHit] = []
        for entity_id in candidates:
            entity = self._entities[entity_id]
            # Hash lookup is only blocking; canonical equality is the decision.
            if standardize_smiles(entity.canonical_smiles) == canonical:
                hits.append(_hit(entity, match_type=self.match_type, score=1.0))
        return hits

    def get(self, entity_id: str) -> MoleculeEntity | None:
        return self._entities.get(entity_id)


class SubstructureIndex:
    """Graph (substructure) matching with RDKit; returns binary matches."""

    match_type = "substructure"

    def __init__(self, entities: Iterable[MoleculeEntity]):
        self._entities: dict[str, MoleculeEntity] = {}
        self._mols: dict[str, Chem.Mol] = {}
        for entity in entities:
            mol = Chem.MolFromSmiles(entity.canonical_smiles)
            if mol is None:
                raise ValueError(f"invalid stored SMILES for {entity.entity_id}")
            self._entities[entity.entity_id] = entity
            self._mols[entity.entity_id] = mol

    def search(
        self,
        query: str,
        *,
        query_kind: str = "smarts",
        use_chirality: bool = False,
    ) -> list[RetrievalHit]:
        if not isinstance(query, str) or not query.strip():
            raise InvalidQueryError("substructure query must not be empty")
        if len(query) > 5000:
            raise InvalidQueryError("substructure query exceeds 5000 characters")
        try:
            if query_kind == "smarts":
                pattern = Chem.MolFromSmarts(query)
            elif query_kind == "smiles":
                pattern = Chem.MolFromSmiles(query)
            else:
                raise ValueError("query_kind must be 'smarts' or 'smiles'")
        except Exception as exc:
            raise InvalidQueryError(f"could not parse {query_kind} query: {exc}") from exc
        if pattern is None:
            raise InvalidQueryError(
                f"invalid {query_kind} query (could not parse): {query[:80]!r}"
            )
        hits: list[RetrievalHit] = []
        for entity_id, mol in self._mols.items():
            matches = mol.GetSubstructMatches(pattern, useChirality=use_chirality)
            if matches:
                hits.append(
                    _hit(
                        self._entities[entity_id],
                        match_type=self.match_type,
                        score=1.0,
                    )
                )
        return hits


class SimilarityIndex:
    """Fingerprint + Tanimoto baseline with explicit candidate ordering."""

    match_type = "similarity"

    def __init__(
        self,
        entities: Iterable[MoleculeEntity],
        encoder: MorganEncoder | None = None,
    ):
        self._entities = list(entities)
        if len({e.entity_id for e in self._entities}) != len(self._entities):
            raise ValueError("duplicate entity_id values")
        self.encoder = encoder or MorganEncoder()
        self._matrix = self.encoder.encode_entities(self._entities)
        self._ids = [e.entity_id for e in self._entities]
        self._row = {eid: i for i, eid in enumerate(self._ids)}

    def search(
        self,
        query_smiles: str,
        *,
        top_k: int = 10,
        exclude_entity_ids: set[str] | None = None,
    ) -> list[RetrievalHit]:
        if top_k < 1:
            raise ValueError("top_k must be >= 1")
        try:
            q = self.encoder.encode_smiles(query_smiles)
        except InvalidStructureError as exc:
            raise InvalidQueryError(str(exc)) from exc
        scores = tanimoto_matrix(q, self._matrix)
        excluded = exclude_entity_ids or set()
        order = np.argsort(-scores, kind="stable")
        hits: list[RetrievalHit] = []
        for idx in order:
            entity_id = self._ids[int(idx)]
            if entity_id in excluded:
                continue
            entity = self._entities[int(idx)]
            hits.append(
                _hit(
                    entity,
                    match_type=self.match_type,
                    score=float(scores[idx]),
                )
            )
            if len(hits) >= top_k:
                break
        return hits

    def vector_for(self, entity_id: str) -> list[float]:
        return self._matrix[self._row[entity_id]].astype(float).tolist()


class VectorIndex:
    """Dense-vector index (FAISS when available, NumPy fallback).

    Vectors are expected to be comparable by inner product (for example
    L2-normalized embeddings); the index returns raw inner-product scores.
    """

    def __init__(
        self,
        vectors: np.ndarray,
        entity_ids: Sequence[str],
        *,
        backend: str = "auto",
    ):
        vectors = np.ascontiguousarray(vectors, dtype=np.float32)
        if vectors.ndim != 2:
            raise ValueError("vectors must be a 2-D array")
        if len(entity_ids) != vectors.shape[0]:
            raise ValueError("entity_ids and vectors have different lengths")
        if len(set(entity_ids)) != len(entity_ids):
            raise ValueError("duplicate entity_ids")
        if backend not in {"auto", "faiss", "numpy"}:
            raise ValueError("backend must be auto, faiss or numpy")
        self.entity_ids = list(entity_ids)
        self.dim = int(vectors.shape[1])
        self._matrix = vectors
        self._faiss = None
        if backend in {"auto", "faiss"}:
            try:
                import faiss

                self._faiss = faiss.IndexFlatIP(self.dim)
                self._faiss.add(vectors)
                backend = "faiss"
            except ImportError:
                if backend == "faiss":
                    raise
                backend = "numpy"
        self.backend = backend

    @classmethod
    def from_encoder(
        cls,
        entity_ids: Sequence[str],
        vectors: np.ndarray,
        *,
        backend: str = "auto",
    ) -> "VectorIndex":
        return cls(vectors, entity_ids, backend=backend)

    def search(
        self, query_vector: np.ndarray, *, top_k: int = 10
    ) -> list[tuple[str, float]]:
        if top_k < 1:
            raise ValueError("top_k must be >= 1")
        q = np.asarray(query_vector, dtype=np.float32).reshape(1, -1)
        if q.shape[1] != self.dim:
            raise ValueError(
                f"query dimension {q.shape[1]} does not match index dim {self.dim}"
            )
        k = min(top_k, len(self.entity_ids))
        if self.backend == "faiss":
            scores, positions = self._faiss.search(q, k)
            return [
                (self.entity_ids[int(pos)], float(score))
                for score, pos in zip(scores[0], positions[0])
                if int(pos) >= 0
            ]
        scores = self._matrix @ q.ravel()
        order = np.argsort(-scores, kind="stable")[:k]
        return [(self.entity_ids[int(i)], float(scores[i])) for i in order]


def stable_vector_hash(vector: np.ndarray) -> str:
    """Small reproducibility helper for embedding audits."""

    return hashlib.sha256(np.asarray(vector, dtype=np.float32).tobytes()).hexdigest()
