"""Mine task-aware hard negative pairs from the training split.

The key safety rule: a pair relevant for a task must never be emitted as a
negative for that task.  For the similarity benchmark, same-Bemis-Murcko-
scaffold pairs are relevant, so they are allowed only as exact-match hard
negatives, not as semantic-similarity negatives.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from PIL import Image
from rdkit import Chem

from .dataset import Dataset
from .fingerprints import MorganEncoder, tanimoto_similarity
from .normalize import (
    InvalidStructureError,
    connectivity_key,
    scaffold_smiles,
)
from .schema import MoleculeEntity


def image_feature(path: str | Path, *, size: int = 32) -> np.ndarray:
    """A deterministic grayscale thumbnail descriptor (image-confusion proxy).

    This is deliberately simple: it only makes candidate pairs for later
    image/OCSR verification; it is not a structure recognition model.
    """

    with Image.open(path) as img:
        gray = img.convert("L").resize((size, size))
        vec = np.asarray(gray, dtype=np.float32).ravel()
    vec = vec - vec.mean()
    norm = float(np.linalg.norm(vec))
    return vec / norm if norm > 1e-8 else np.zeros_like(vec)


def image_cosine(feature_a: np.ndarray, feature_b: np.ndarray) -> float:
    a = np.asarray(feature_a, dtype=np.float32).ravel()
    b = np.asarray(feature_b, dtype=np.float32).ravel()
    if a.shape != b.shape:
        raise ValueError("image feature shapes differ")
    if not a.any() or not b.any():
        return 0.0
    return float(np.clip(np.dot(a, b), -1.0, 1.0))


@dataclass(frozen=True)
class HardNegativePair:
    query_id: str
    candidate_id: str
    tanimoto: float
    relationship: str
    same_scaffold: bool
    same_formula: bool
    same_connectivity: bool
    image_similarity: float | None
    negative_for: tuple[str, ...]
    categories: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["negative_for"] = list(self.negative_for)
        data["categories"] = list(self.categories)
        return data


def _formula(smiles: str) -> str:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise InvalidStructureError(f"cannot compute formula for {smiles!r}")
    from rdkit.Chem import rdMolDescriptors

    return rdMolDescriptors.CalcMolFormula(mol)


def mine_hard_negatives(
    dataset: Dataset,
    *,
    entity_ids: Iterable[str] | None = None,
    data_dir: str | Path | None = None,
    min_tanimoto: float = 0.4,
    image_similarity_threshold: float = 0.8,
    max_per_query: int = 10,
) -> dict[str, Any]:
    """Return sorted hard-negative candidates plus label-policy metadata.

    If ``data_dir`` is given, image records are resolved relative to it and
    a 32x32 grayscale cosine is used only as an "image confusion proxy".
    ``max_per_query`` keeps the strongest candidates (ordered by relationship
    priority, then Tanimoto).
    """

    selected = set(entity_ids) if entity_ids is not None else None
    entities = [
        e
        for e in dataset.entities
        if selected is None or e.entity_id in selected
    ]
    if len(entities) < 2:
        return {
            "params": {
                "min_tanimoto": min_tanimoto,
                "image_similarity_threshold": image_similarity_threshold,
                "max_per_query": max_per_query,
                "n_entities": len(entities),
            },
            "pairs": [],
            "counts": {},
        }
    encoder = MorganEncoder()
    fingerprints = encoder.encode_entities(entities)
    by_id = {e.entity_id: e for e in entities}
    connectivity = {
        e.entity_id: connectivity_key(e.canonical_smiles) for e in entities
    }
    scaffolds = {
        e.entity_id: (scaffold_smiles(e.canonical_smiles) or "__ACYCLIC__")
        for e in entities
    }
    formulas = {e.entity_id: _formula(e.canonical_smiles) for e in entities}
    image_features: dict[str, np.ndarray] = {}
    if data_dir is not None:
        root = Path(data_dir)
        for mod in dataset.modalities:
            if mod.modality != "image" or mod.entity_id not in by_id:
                continue
            path = root / mod.value
            if path.exists():
                image_features[mod.entity_id] = image_feature(path)

    priority = {
        "stereoisomer": 0,
        "constitutional_isomer": 1,
        "same_scaffold_different_substituent": 2,
        "high_similarity_different_scaffold": 3,
        "image_confusable_proxy_only": 4,
    }
    rows: list[HardNegativePair] = []
    n = len(entities)
    for i in range(n):
        a = entities[i]
        candidates: list[HardNegativePair] = []
        for j in range(n):
            if i == j:
                continue
            b = entities[j]
            if a.canonical_smiles == b.canonical_smiles:
                # Same structure under two IDs is not a negative; resolve the
                # duplicate in data curation first.
                continue
            same_conn = connectivity[a.entity_id] == connectivity[b.entity_id]
            if (
                same_conn
                and a.canonical_smiles != b.canonical_smiles
            ):
                relationship = "stereoisomer"
            elif formulas[a.entity_id] == formulas[b.entity_id]:
                relationship = "constitutional_isomer"
            elif scaffolds[a.entity_id] == scaffolds[b.entity_id]:
                relationship = "same_scaffold_different_substituent"
            else:
                relationship = "high_similarity_different_scaffold"
            similarity = tanimoto_similarity(fingerprints[i], fingerprints[j])
            image_sim: float | None = None
            if a.entity_id in image_features and b.entity_id in image_features:
                image_sim = round(
                    image_cosine(
                        image_features[a.entity_id], image_features[b.entity_id]
                    ),
                    6,
                )
            image_proxy = (
                image_sim is not None
                and image_sim >= image_similarity_threshold
            )
            if similarity < min_tanimoto and relationship == "high_similarity_different_scaffold":
                # Low-similarity different-scaffold pairs are not hard.
                if not image_proxy:
                    continue
                relationship = "image_confusable_proxy_only"
            elif similarity < min_tanimoto and relationship == "same_scaffold_different_substituent":
                if not image_proxy:
                    continue
            categories = [relationship]
            if image_proxy and "image_confusable_proxy" not in categories:
                categories.append("image_confusable_proxy")
            same_scaffold = scaffolds[a.entity_id] == scaffolds[b.entity_id]
            negative_for: list[str] = ["exact_match"]
            # A same-scaffold pair is relevant for similarity retrieval under
            # the fixed benchmark policy and must NOT be a negative there.
            if not same_scaffold:
                negative_for.append("similarity_scaffold")
            candidates.append(
                HardNegativePair(
                    query_id=a.entity_id,
                    candidate_id=b.entity_id,
                    tanimoto=round(float(similarity), 6),
                    relationship=relationship,
                    same_scaffold=same_scaffold,
                    same_formula=formulas[a.entity_id] == formulas[b.entity_id],
                    same_connectivity=same_conn,
                    image_similarity=image_sim,
                    negative_for=tuple(negative_for),
                    categories=tuple(categories),
                )
            )
        candidates.sort(
            key=lambda r: (
                priority.get(r.relationship, 99),
                -r.tanimoto,
                r.candidate_id,
            )
        )
        rows.extend(candidates[:max_per_query])

    relationship_counts: dict[str, int] = {}
    task_counts = {"exact_match": 0, "similarity_scaffold": 0}
    image_proxy_count = 0
    for row in rows:
        relationship_counts[row.relationship] = relationship_counts.get(row.relationship, 0) + 1
        for task in row.negative_for:
            task_counts[task] = task_counts.get(task, 0) + 1
        if "image_confusable_proxy" in row.categories:
            image_proxy_count += 1
    return {
        "params": {
            "min_tanimoto": min_tanimoto,
            "image_similarity_threshold": image_similarity_threshold,
            "max_per_query": max_per_query,
            "n_entities": len(entities),
            "entity_scope": sorted(e.entity_id for e in entities),
        },
        "label_policy": {
            "exact_match": "any non-identical entity is a negative",
            "similarity_scaffold": "same Bemis-Murcko scaffold is relevant and never a negative; different-scaffold candidates are negatives",
        },
        "counts": {
            "pairs": len(rows),
            "by_relationship": relationship_counts,
            "by_task": task_counts,
            "image_confusable_proxy_pairs": image_proxy_count,
        },
        "pairs": [row.to_dict() for row in rows],
    }
