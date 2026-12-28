"""Masked atom/bond reconstruction + contrastive pretraining for graph encoders."""

from __future__ import annotations

import copy
import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
from torch.nn import functional as F

from ..encoders.graph import (
    BatchGraphs,
    GraphData,
    GraphFeaturizer,
    MolecularGraphEncoder,
    collate_graphs,
    mask_atoms,
    mask_bonds,
)
from ..encoders.text import smiles_character_features
from .losses import symmetric_infonce


@dataclass
class MaskedPretrainConfig:
    epochs: int = 60
    batch_size: int = 22
    lr: float = 1e-3
    weight_decay: float = 1e-4
    atom_mask_rate: float = 0.15
    bond_mask_rate: float = 0.15
    atom_loss_weight: float = 1.0
    bond_loss_weight: float = 1.0
    contrastive_weight: float = 0.5
    temperature: float = 0.2
    seed: int = 42
    device: str = "cpu"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _batch_smiles_features(graphs: Sequence[GraphData], smiles_dim: int) -> torch.Tensor:
    return torch.from_numpy(
        np.stack(
            [smiles_character_features(g.smiles, smiles_dim) for g in graphs]
        ).astype(np.float32)
    )


def _sample_atom_mask(batch: BatchGraphs, rate: float, generator: torch.Generator) -> torch.Tensor:
    dev = batch.atom_type.device
    mask = torch.zeros(batch.atom_type.shape[0], dtype=torch.bool, device=dev)
    for gi in range(batch.num_graphs):
        nodes = torch.nonzero(batch.batch == gi, as_tuple=False).flatten()
        if nodes.numel() < 2:
            continue
        k = max(1, int(round(int(nodes.numel()) * rate)))
        k = min(k, int(nodes.numel()) - 1)
        local = torch.randperm(nodes.numel(), generator=generator)[:k]
        mask[nodes[local]] = True
    return mask


def _sample_bond_mask(batch: BatchGraphs, rate: float, generator: torch.Generator) -> torch.Tensor:
    unique_bonds = torch.unique(batch.bond_index)
    if unique_bonds.numel() < 2:
        return torch.zeros(0, dtype=torch.long, device=batch.bond_index.device)
    k = max(1, int(round(int(unique_bonds.numel()) * rate)))
    k = min(k, int(unique_bonds.numel()) - 1)
    return unique_bonds[torch.randperm(unique_bonds.numel(), generator=generator)[:k]]


def _forward_with_smiles(
    model: MolecularGraphEncoder,
    batch: BatchGraphs,
    graphs: Sequence[GraphData],
) -> dict[str, torch.Tensor]:
    sf = (
        _batch_smiles_features(graphs, model.config.smiles_dim)
        if model.config.use_smiles
        else None
    )
    if sf is not None:
        sf = sf.to(batch.atom_type.device)
    return model(batch, sf)


def train_step(
    model: MolecularGraphEncoder,
    batch: BatchGraphs,
    *,
    config: MaskedPretrainConfig,
    graphs: Sequence[GraphData],
    generator: torch.Generator,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute one masked-reconstruction + contrastive loss."""

    node_mask = _sample_atom_mask(batch, config.atom_mask_rate, generator)
    bond_mask = _sample_bond_mask(batch, config.bond_mask_rate, generator)

    atom_labels = batch.atom_type[node_mask].clone()
    bond_labels = batch.bond_type[torch.isin(batch.bond_index, bond_mask)].clone()
    masked_batch = mask_bonds(mask_atoms(batch, node_mask), bond_mask)
    out = _forward_with_smiles(model, masked_batch, graphs)
    atom_logits = out["atom_logits"][node_mask]
    atom_loss = (
        F.cross_entropy(atom_logits, atom_labels)
        if atom_logits.shape[0]
        else torch.zeros((), device=atom_logits.device)
    )
    edge_sel = torch.isin(batch.bond_index, bond_mask)
    bond_logits_all = out["bond_logits"]
    bond_loss = (
        F.cross_entropy(bond_logits_all[edge_sel], bond_labels)
        if bond_logits_all.shape[0] and bond_labels.numel()
        else torch.zeros((), device=atom_logits.device)
    )

    # Two stochastic dropout views from the same graph provide the contrastive
    # signal; both are computed in training mode so dropout is active.
    view1 = _forward_with_smiles(model, batch, graphs)["mol_embedding"]
    view2 = _forward_with_smiles(model, batch, graphs)["mol_embedding"]
    cont_loss = symmetric_infonce(view1 @ view2.T, temperature=config.temperature)
    total = (
        config.atom_loss_weight * atom_loss
        + config.bond_loss_weight * bond_loss
        + config.contrastive_weight * cont_loss
    )
    with torch.no_grad():
        atom_acc = (
            (atom_logits.argmax(dim=-1) == atom_labels).float().mean().item()
            if atom_labels.numel()
            else 0.0
        )
        bond_acc = (
            (bond_logits_all[edge_sel].argmax(dim=-1) == bond_labels)
            .float()
            .mean()
            .item()
            if bond_labels.numel()
            else 0.0
        )
    return total, {
        "loss": float(total.detach().cpu()),
        "atom_loss": float(atom_loss.detach().cpu()),
        "bond_loss": float(bond_loss.detach().cpu()),
        "contrastive_loss": float(cont_loss.detach().cpu()),
        "atom_masked_accuracy": atom_acc,
        "bond_masked_accuracy": bond_acc,
        "masked_atoms": int(node_mask.sum().item()),
        "masked_bonds": int(len(bond_mask)),
    }


@torch.no_grad()
def embed_graphs(
    model: MolecularGraphEncoder,
    graphs: Sequence[GraphData],
    *,
    batch_size: int = 64,
) -> torch.Tensor:
    model.eval()
    chunks: list[torch.Tensor] = []
    for start in range(0, len(graphs), batch_size):
        part = list(graphs[start : start + batch_size])
        batch = collate_graphs(part)
        sf = (
            _batch_smiles_features(part, model.config.smiles_dim)
            if model.config.use_smiles
            else None
        )
        chunks.append(model(batch, sf)["mol_embedding"])
    if not chunks:
        return torch.zeros((0, model.config.hidden_dim))
    return torch.cat(chunks, dim=0)


def pretrain_graph_encoder(
    graphs: Sequence[GraphData],
    *,
    config: MaskedPretrainConfig | None = None,
    model_config: Any | None = None,
    checkpoint_path: str | Path | None = None,
    history_path: str | Path | None = None,
    verbose: bool = True,
) -> tuple[MolecularGraphEncoder, list[dict[str, Any]]]:
    config = config or MaskedPretrainConfig()
    seed_everything(config.seed)
    device = torch.device(config.device)
    model = MolecularGraphEncoder(model_config).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.lr, weight_decay=config.weight_decay
    )
    generator = torch.Generator(device="cpu").manual_seed(config.seed)
    history: list[dict[str, Any]] = []
    order = list(range(len(graphs)))
    for epoch in range(1, config.epochs + 1):
        model.train()
        seed_everything(config.seed + epoch)
        random.shuffle(order)
        epoch_rows: list[dict[str, float]] = []
        for start in range(0, len(order), config.batch_size):
            indices = order[start : start + config.batch_size]
            part_graphs = [graphs[i] for i in indices]
            batch = collate_graphs(part_graphs).to(device)
            optimizer.zero_grad(set_to_none=True)
            loss, metrics = train_step(
                model,
                batch,
                config=config,
                graphs=part_graphs,
                generator=generator,
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            epoch_rows.append(metrics)
        row = {
            "epoch": epoch,
            **{
                key: float(np.mean([r[key] for r in epoch_rows]))
                for key in epoch_rows[0]
            },
        }
        history.append(row)
        if verbose and (epoch == 1 or epoch % 10 == 0 or epoch == config.epochs):
            print(
                f"epoch {epoch:03d} loss={row['loss']:.4f} "
                f"atom_acc={row['atom_masked_accuracy']:.3f} "
                f"bond_acc={row['bond_masked_accuracy']:.3f}"
            )

    checkpoint = {
        "model_class": "MolecularGraphEncoder",
        "model_config": model.config.to_dict(),
        "pretrain_config": config.to_dict(),
        "state_dict": model.state_dict(),
        "history": history,
        "n_graphs": len(graphs),
    }
    if checkpoint_path is not None:
        checkpoint_path = Path(checkpoint_path)
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(checkpoint, checkpoint_path)
    if history_path is not None:
        history_path = Path(history_path)
        history_path.parent.mkdir(parents=True, exist_ok=True)
        history_path.write_text(
            json.dumps(
                {
                    "config": config.to_dict(),
                    "model_config": model.config.to_dict(),
                    "history": history,
                },
                ensure_ascii=False,
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
    return model, history


def load_graph_checkpoint(path: str | Path) -> MolecularGraphEncoder:
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    from ..encoders.graph import GraphEncoderConfig

    model = MolecularGraphEncoder(GraphEncoderConfig(**checkpoint["model_config"]))
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model
