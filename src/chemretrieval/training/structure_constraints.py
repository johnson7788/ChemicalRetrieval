"""Atom/bond/functional-group/scaffold constraints for cross-modal alignment."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from rdkit import Chem

from ..encoders.graph import (
    BOND_TYPE_INDEX,
    BOND_TYPE_NAMES,
    DEFAULT_FUNCTIONAL_GROUPS,
    BatchGraphs,
    GraphData,
)
from ..normalize import scaffold_smiles
from .losses import anchored_infonce, multilabel_constraint_loss

ATTRIBUTE_ATOMIC_NUMBERS = (6, 7, 8, 9, 15, 16, 17, 35, 53)
NUM_STRUCTURAL_ATTRIBUTES = (
    len(ATTRIBUTE_ATOMIC_NUMBERS)
    + len(BOND_TYPE_NAMES)
    + len(DEFAULT_FUNCTIONAL_GROUPS)
)


@dataclass
class ConstraintWeights:
    atom: float = 0.15
    bond: float = 0.15
    functional_group: float = 0.15
    scaffold: float = 0.15
    attribute: float = 0.2
    scaffold_class: float = 0.2
    temperature: float = 0.1

    def to_dict(self) -> dict[str, float]:
        return self.__dict__.copy()


def structural_attribute_targets(graphs: Sequence[GraphData]) -> torch.Tensor:
    """Per-molecule structural attribute targets.

    Layout: normalized element counts, normalized bond-type fractions, then
    binary functional-group presence for ``DEFAULT_FUNCTIONAL_GROUPS``.
    All values lie in [0, 1], suitable for BCE-with-logits.
    """

    rows: list[list[float]] = []
    group_names = list(DEFAULT_FUNCTIONAL_GROUPS)
    for graph in graphs:
        mol = Chem.MolFromSmiles(graph.smiles)
        if mol is None:
            raise ValueError(f"invalid graph SMILES {graph.smiles!r}")
        heavy = max(1, mol.GetNumHeavyAtoms())
        atom_counts = {z: 0 for z in ATTRIBUTE_ATOMIC_NUMBERS}
        for atom in mol.GetAtoms():
            z = atom.GetAtomicNum()
            if z in atom_counts:
                atom_counts[z] += 1
        row = [atom_counts[z] / heavy for z in ATTRIBUTE_ATOMIC_NUMBERS]

        bond_counts = [0.0] * len(BOND_TYPE_NAMES)
        for bond in mol.GetBonds():
            name = str(bond.GetBondType()).split(".")[-1]
            idx = BOND_TYPE_INDEX.get(name)
            if idx is not None and idx < len(bond_counts):
                bond_counts[idx] += 1.0
        total_bonds = max(1, mol.GetNumBonds())
        row.extend(v / total_bonds for v in bond_counts)

        # group ids were assigned in DEFAULT_FUNCTIONAL_GROUPS order.
        group_present = {i: float(i in graph.functional_groups) for i in range(len(group_names))}
        row.extend(group_present[i] for i in range(len(group_names)))
        assert len(row) == NUM_STRUCTURAL_ATTRIBUTES, len(row)
        rows.append(row)
    if not rows:
        return torch.zeros((0, NUM_STRUCTURAL_ATTRIBUTES), dtype=torch.float32)
    return torch.tensor(rows, dtype=torch.float32)


def fit_scaffold_vocab(graphs: Sequence[GraphData]) -> dict[str, int]:
    """Build a scaffold label vocabulary from training graphs only."""

    names = sorted(
        {
            scaffold_smiles(g.smiles) or "__ACYCLIC__"
            for g in graphs
        }
    )
    return {name: i for i, name in enumerate(names)}


def scaffold_targets(
    graphs: Sequence[GraphData],
    vocab: dict[str, int],
) -> torch.Tensor:
    labels = []
    for g in graphs:
        name = scaffold_smiles(g.smiles) or "__ACYCLIC__"
        labels.append(vocab.get(name, -1))
    return torch.tensor(labels, dtype=torch.long)


class StructuralConstraintModule(nn.Module):
    """Auxiliary heads for local structural constraints.

    This module is intentionally separable from ``MultimodalChemModel``: the
    whole-molecule-only ablation simply omits it.
    """

    def __init__(
        self,
        graph_dim: int,
        shared_dim: int,
        n_attributes: int = NUM_STRUCTURAL_ATTRIBUTES,
        n_scaffolds: int = 1,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.local_projector = nn.Sequential(
            nn.Linear(graph_dim, shared_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(shared_dim, shared_dim),
        )
        self.attribute_head = nn.Sequential(
            nn.LayerNorm(shared_dim),
            nn.Linear(shared_dim, n_attributes),
        )
        self.scaffold_head = nn.Sequential(
            nn.LayerNorm(shared_dim),
            nn.Linear(shared_dim, n_scaffolds),
        )

    def _local(self, graph_out: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.local_projector(graph_out), dim=-1)

    def forward(
        self,
        graph_out: dict[str, torch.Tensor],
        batch: BatchGraphs,
        image_embedding: torch.Tensor,
        text_embedding: torch.Tensor,
        *,
        attribute_targets: torch.Tensor,
        scaffold_labels: torch.Tensor,
        weights: ConstraintWeights | None = None,
    ) -> dict[str, torch.Tensor]:
        weights = weights or ConstraintWeights()
        img = F.normalize(image_embedding, dim=-1)
        txt = F.normalize(text_embedding, dim=-1)
        h = graph_out["atom_embeddings"]
        local = self._local(h)

        def global_alignment(anchors: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
            return 0.5 * (
                anchored_infonce(anchors, img, targets, temperature=weights.temperature)
                + anchored_infonce(anchors, txt, targets, temperature=weights.temperature)
            )

        losses: dict[str, torch.Tensor] = {}
        losses["atom"] = global_alignment(local, batch.batch)

        if batch.edge_index.numel():
            src, dst = batch.edge_index
            bond_h = self._local(0.5 * (h[src] + h[dst]))
            losses["bond"] = global_alignment(bond_h, batch.batch[src])
        else:
            losses["bond"] = torch.zeros((), device=h.device, dtype=h.dtype)

        if batch.group_anchors:
            group_h = torch.stack(
                [h[nodes].mean(dim=0) for _, nodes in batch.group_anchors]
            )
            group_local = F.normalize(self.local_projector(group_h), dim=-1)
            group_targets = torch.tensor(
                [gi for gi, _ in batch.group_anchors],
                dtype=torch.long,
                device=h.device,
            )
            losses["functional_group"] = global_alignment(group_local, group_targets)
        else:
            losses["functional_group"] = torch.zeros((), device=h.device, dtype=h.dtype)

        scaffold_vectors: list[torch.Tensor] = []
        scaffold_graph: list[int] = []
        if batch.scaffold_mask is not None and batch.scaffold_mask.any():
            for gi in range(batch.num_graphs):
                members = (batch.batch == gi) & batch.scaffold_mask
                if members.any():
                    scaffold_vectors.append(h[members].mean(dim=0))
                    scaffold_graph.append(gi)
        if scaffold_vectors and len(scaffold_graph) >= 2:
            scaffold_local = F.normalize(
                self.local_projector(torch.stack(scaffold_vectors)), dim=-1
            )
            losses["scaffold"] = global_alignment(
                scaffold_local,
                torch.tensor(scaffold_graph, dtype=torch.long, device=h.device),
            )
        else:
            losses["scaffold"] = torch.zeros((), device=h.device, dtype=h.dtype)

        attr_img = self.attribute_head(img)
        attr_txt = self.attribute_head(txt)
        losses["attribute"] = 0.5 * (
            multilabel_constraint_loss(attr_img, attribute_targets.to(h.device))
            + multilabel_constraint_loss(attr_txt, attribute_targets.to(h.device))
        )

        valid = scaffold_labels.to(h.device) >= 0
        if valid.any():
            labels = scaffold_labels.to(h.device)[valid]
            scaffold_logits_img = self.scaffold_head(img)[valid]
            scaffold_logits_txt = self.scaffold_head(txt)[valid]
            losses["scaffold_class"] = 0.5 * (
                F.cross_entropy(scaffold_logits_img, labels)
                + F.cross_entropy(scaffold_logits_txt, labels)
            )
        else:
            losses["scaffold_class"] = torch.zeros((), device=h.device, dtype=h.dtype)

        total = (
            weights.atom * losses["atom"]
            + weights.bond * losses["bond"]
            + weights.functional_group * losses["functional_group"]
            + weights.scaffold * losses["scaffold"]
            + weights.attribute * losses["attribute"]
            + weights.scaffold_class * losses["scaffold_class"]
        )
        return {"loss": total, **losses}
