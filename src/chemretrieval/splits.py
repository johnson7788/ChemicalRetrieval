"""Entity-disjoint and Bemis-Murcko scaffold-disjoint dataset splits."""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Any, Iterable, Mapping

from .normalize import scaffold_smiles


@dataclass(frozen=True)
class Split:
    name: str
    entity_ids: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "entity_ids": list(self.entity_ids)}


def assign_entity_split(
    entity_ids: Iterable[str],
    *,
    fractions: tuple[float, float, float] = (0.8, 0.1, 0.1),
    seed: int = 42,
) -> dict[str, list[str]]:
    """Deterministically split entities, never splitting an entity itself."""

    if len(fractions) != 3 or abs(sum(fractions) - 1.0) > 1e-6:
        raise ValueError("fractions must contain train/val/test values summing to 1")
    ids = sorted(set(entity_ids))
    if not ids:
        return {"train": [], "val": [], "test": []}
    rng = random.Random(seed)
    rng.shuffle(ids)
    n = len(ids)
    n_val = max(1, round(n * fractions[1])) if n >= 3 else 0
    n_test = max(1, round(n * fractions[2])) if n >= 3 else 0
    n_train = n - n_val - n_test
    if n_train < 1:
        raise ValueError("at least one training entity is required")
    return {
        "train": sorted(ids[:n_train]),
        "val": sorted(ids[n_train : n_train + n_val]),
        "test": sorted(ids[n_train + n_val :]),
    }


def assign_scaffold_split(
    entities: Iterable[Any],
    *,
    fractions: tuple[float, float, float] = (0.8, 0.1, 0.1),
    seed: int = 42,
) -> dict[str, list[str]]:
    """Group by Bemis-Murcko scaffold, then greedily fill train/val/test.

    Each entity may be a MoleculeEntity or a (entity_id, smiles) pair. Entire
    scaffold groups are kept together, so a scaffold present in train cannot
    appear in val or test.
    """

    groups: dict[str, list[str]] = {}
    for item in entities:
        if hasattr(item, "canonical_smiles"):
            entity_id, smiles = item.entity_id, item.canonical_smiles
        else:
            entity_id, smiles = item
        key = scaffold_smiles(smiles) or "__ACYCLIC__"
        groups.setdefault(key, []).append(entity_id)
    if not groups:
        return {"train": [], "val": [], "test": []}

    rng = random.Random(seed)
    keys = sorted(groups)
    rng.shuffle(keys)
    # Larger groups first; ties remain deterministic via the seeded shuffle.
    keys.sort(key=lambda k: -len(groups[k]))
    total = sum(len(v) for v in groups.values())
    targets = [fractions[0] * total, fractions[1] * total, fractions[2] * total]
    counts = [0, 0, 0]
    names = ("train", "val", "test")
    assigned: dict[str, list[str]] = {n: [] for n in names}
    for key in keys:
        # Choose the split with the largest relative deficit, preferring train.
        deficits = [
            (targets[i] - counts[i]) / targets[i] if targets[i] else -1e9
            for i in range(3)
        ]
        idx = max(range(3), key=lambda i: (deficits[i], -i))
        assigned[names[idx]].extend(groups[key])
        counts[idx] += len(groups[key])
    return {n: sorted(assigned[n]) for n in names}


def check_entity_disjoint(splits: Mapping[str, Iterable[str]]) -> list[str]:
    """Return leaked entity IDs appearing in more than one split."""

    seen: dict[str, str] = {}
    leaks: set[str] = set()
    for name, ids in splits.items():
        for entity_id in ids:
            if entity_id in seen and seen[entity_id] != name:
                leaks.add(entity_id)
            seen[entity_id] = name
    return sorted(leaks)


def check_scaffold_disjoint(
    splits: Mapping[str, Iterable[str]],
    scaffold_by_entity: Mapping[str, str],
    *,
    check_splits: tuple[str, ...] = ("train", "test"),
) -> list[str]:
    """Return scaffolds shared across the requested pair of splits."""

    sets = []
    for name in check_splits:
        sets.append({scaffold_by_entity[i] for i in splits.get(name, []) if i in scaffold_by_entity})
    if len(sets) < 2:
        return []
    shared = set.intersection(*sets)
    return sorted(shared)


def check_leakage(
    splits: Mapping[str, Iterable[str]],
    *,
    scaffold_by_entity: Mapping[str, str] | None = None,
    scaffold_pair: tuple[str, str] = ("train", "test"),
) -> dict[str, list[str]]:
    """Report entity-level leaks and, when scaffolds are given, scaffold leaks."""

    result = {"entity_leaks": check_entity_disjoint(splits)}
    if scaffold_by_entity is not None:
        result["scaffold_leaks"] = check_scaffold_disjoint(
            splits, scaffold_by_entity, check_splits=scaffold_pair
        )
    return result


def splits_to_dict(splits: Mapping[str, Iterable[str]]) -> dict[str, list[str]]:
    return {name: sorted(ids) for name, ids in splits.items()}
