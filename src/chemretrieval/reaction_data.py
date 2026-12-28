"""Reaction seed loading, graph featurization and condition featurization."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .encoders.graph import GraphData, GraphFeaturizer
from .encoders.text import hashing_text_features
from .schema import ReactionRecord


def condition_text(record: ReactionRecord) -> str:
    c = record.conditions
    temp = c.get("temperature_c")
    parts = [
        f"temperature {temp:.1f} celsius" if temp is not None else "temperature unknown"
    ]
    solvents = c.get("solvents") or []
    catalysts = c.get("catalysts") or []
    reagents = c.get("reagents") or []
    parts.append("solvents " + (" ".join(solvents) if solvents else "none"))
    parts.append("catalysts " + (" ".join(catalysts) if catalysts else "none"))
    parts.append("reagents " + (" ".join(reagents) if reagents else "none"))
    return "; ".join(parts)


@dataclass
class ReactionSeed:
    reactions: list[ReactionRecord]
    splits: dict[str, list[str]]
    product_splits: dict[str, list[str]]
    manifest: dict[str, Any]
    molecules: list[str]
    graphs: list[GraphData]
    graph_index: dict[str, int]
    condition_features: torch.Tensor

    @property
    def reaction_index(self) -> dict[str, int]:
        return {r.reaction_id: i for i, r in enumerate(self.reactions)}

    def reactions_for_split(self, split: str) -> list[ReactionRecord]:
        wanted = set(self.splits[split])
        return [r for r in self.reactions if r.reaction_id in wanted]

    def product_gallery(self) -> list[str]:
        return sorted({r.products[0] for r in self.reactions})


def load_reaction_seed(
    data_dir: str | Path = "data/reactions/ord_seed",
    *,
    condition_dim: int = 512,
    featurize: bool = True,
) -> ReactionSeed:
    root = Path(data_dir)
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    splits_payload = json.loads((root / "splits.json").read_text(encoding="utf-8"))
    reactions = [
        ReactionRecord.from_dict(json.loads(line))
        for line in (root / "reactions.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if len(reactions) != manifest["n_reactions"]:
        raise ValueError("reaction count does not match manifest")
    if not featurize:
        return ReactionSeed(
            reactions=reactions,
            splits=splits_payload["reaction_id"],
            product_splits=splits_payload["product_smiles"],
            manifest=manifest,
            molecules=[],
            graphs=[],
            graph_index={},
            condition_features=torch.zeros((len(reactions), condition_dim)),
        )

    molecules = sorted(
        {r.products[0] for r in reactions}
        | {s for r in reactions for s in r.reactants}
    )
    featurizer = GraphFeaturizer()
    graphs = [featurizer.featurize_smiles(s) for s in molecules]
    graph_index = {s: i for i, s in enumerate(molecules)}
    condition_features = torch.from_numpy(
        np.stack(
            [hashing_text_features(condition_text(r), dim=condition_dim) for r in reactions]
        ).astype(np.float32)
    )
    return ReactionSeed(
        reactions=reactions,
        splits=splits_payload["reaction_id"],
        product_splits=splits_payload["product_smiles"],
        manifest=manifest,
        molecules=molecules,
        graphs=graphs,
        graph_index=graph_index,
        condition_features=condition_features,
    )
