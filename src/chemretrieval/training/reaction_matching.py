"""Train the reaction-context encoder to match molecules and reaction records."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

from ..encoders.graph import GraphEncoderConfig, MolecularGraphEncoder, collate_graphs
from ..encoders.reaction import ReactionEncoderConfig, ReactionMatchingModel
from ..reaction_data import ReactionSeed
from ..retrieval.metrics import recall_at_k
from .losses import cross_modal_matching_loss, symmetric_infonce
from .pretrain import seed_everything


@dataclass
class ReactionMatchingConfig:
    epochs: int = 200
    lr: float = 1e-3
    weight_decay: float = 1e-4
    temperature: float = 0.07
    matching_weight: float = 0.5
    seed: int = 42
    device: str = "cpu"
    train_graph_encoder: bool = True
    one_per_product: bool = True

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _representatives(records, one_per_product: bool):
    if not one_per_product:
        return list(records)
    chosen: dict[str, Any] = {}
    for record in records:
        product = record.products[0]
        yield_value = record.conditions.get("yield_percent")
        score = (-(yield_value if yield_value is not None else -1.0), record.reaction_id)
        if product not in chosen or score < chosen[product][0]:
            chosen[product] = (score, record)
    return [pair[1] for pair in sorted(chosen.values(), key=lambda p: p[1].reaction_id)]


def _context_tensors(
    seed: ReactionSeed,
    records: Sequence[Any],
    *,
    device: str | torch.device = "cpu",
):
    reaction_index = seed.reaction_index
    reactant_indices: list[int] = []
    reactant_batch: list[int] = []
    condition_rows: list[int] = []
    for bi, record in enumerate(records):
        for smile in record.reactants:
            reactant_indices.append(seed.graph_index[smile])
            reactant_batch.append(bi)
        condition_rows.append(reaction_index[record.reaction_id])
    return (
        torch.tensor(reactant_indices, dtype=torch.long, device=device),
        torch.tensor(reactant_batch, dtype=torch.long, device=device),
        seed.condition_features[condition_rows].to(device),
    )


def _encode_all_molecules(model: ReactionMatchingModel, seed: ReactionSeed, device):
    batch = collate_graphs(seed.graphs).to(device)
    return model.encode_molecules(batch)


@torch.no_grad()
def reaction_metrics(model: ReactionMatchingModel, seed: ReactionSeed, split: str) -> dict[str, Any]:
    """Reaction-context -> product retrieval using all unique products as gallery."""

    device = next(model.parameters()).device
    model.eval()
    molecule_emb = _encode_all_molecules(model, seed, device)
    products = seed.product_gallery()
    product_idx = torch.tensor(
        [seed.graph_index[s] for s in products], dtype=torch.long, device=device
    )
    z_products = model.encode_products(molecule_emb[product_idx])
    reaction_records = seed.reactions_for_split(split)
    r_idx, r_batch, cond = _context_tensors(seed, reaction_records, device=device)
    z_query = model.encode_contexts(molecule_emb[r_idx], r_batch, cond)
    sim = z_query @ z_products.T
    order = sim.argsort(dim=-1, descending=True)
    product_position = {p: i for i, p in enumerate(products)}
    ranks: list[int] = []
    errors: list[dict[str, Any]] = []
    for qi, record in enumerate(reaction_records):
        target = product_position[record.products[0]]
        row = order[qi].tolist()
        rank = row.index(target) + 1
        ranks.append(rank)
        if rank > 1:
            top = row[0]
            errors.append(
                {
                    "reaction_id": record.reaction_id,
                    "true_product": record.products[0],
                    "predicted_product": products[top],
                    "predicted_score": round(float(sim[qi, top]), 6),
                    "target_rank": rank,
                }
            )
    n = len(ranks)
    result = {
        "split": split,
        "n_reactions": n,
        "n_unique_products": len({r.products[0] for r in reaction_records}),
        "gallery_size": len(products),
        "recall@1": round(sum(r <= 1 for r in ranks) / n, 6) if n else None,
        "recall@5": round(sum(r <= 5 for r in ranks) / n, 6) if n else None,
        "recall@10": round(sum(r <= 10 for r in ranks) / n, 6) if n else None,
        "mrr": round(sum(1.0 / r for r in ranks) / n, 6) if n else None,
        "top1_errors": errors[:30],
        "n_top1_errors": sum(1 for r in ranks if r > 1),
    }
    return result


@torch.no_grad()
def product_to_reaction_metrics(
    model: ReactionMatchingModel, seed: ReactionSeed, split: str
) -> dict[str, Any]:
    """Product query -> its recorded reaction contexts (all 750 contexts)."""

    device = next(model.parameters()).device
    model.eval()
    molecule_emb = _encode_all_molecules(model, seed, device)
    all_r = seed.reactions
    r_idx, r_batch, cond = _context_tensors(seed, all_r, device=device)
    z_contexts = model.encode_contexts(molecule_emb[r_idx], r_batch, cond)
    gallery_product = {r.products[0] for r in seed.reactions_for_split(split)}
    queries = sorted(gallery_product)
    product_idx = torch.tensor(
        [seed.graph_index[s] for s in queries], dtype=torch.long, device=device
    )
    z_products = model.encode_products(molecule_emb[product_idx])
    sim = z_products @ z_contexts.T
    order = sim.argsort(dim=-1, descending=True)
    relevant_by_product: dict[str, set[int]] = {}
    for i, record in enumerate(all_r):
        relevant_by_product.setdefault(record.products[0], set()).add(i)
    ranks: list[int] = []
    for qi, product in enumerate(queries):
        relevant = relevant_by_product[product]
        row = order[qi].tolist()
        rank = next(iter(pos + 1 for pos, idx in enumerate(row) if idx in relevant))
        ranks.append(rank)
    n = len(ranks)
    return {
        "split": split,
        "n_products": n,
        "gallery_contexts": len(all_r),
        "recall@1": round(sum(r <= 1 for r in ranks) / n, 6) if n else None,
        "recall@5": round(sum(r <= 5 for r in ranks) / n, 6) if n else None,
        "mrr": round(sum(1.0 / r for r in ranks) / n, 6) if n else None,
    }


def train_reaction_matching(
    seed: ReactionSeed,
    model: ReactionMatchingModel,
    *,
    config: ReactionMatchingConfig,
    checkpoint_path: str | Path | None = None,
    verbose: bool = True,
) -> list[dict[str, float]]:
    seed_everything(config.seed)
    device = torch.device(config.device)
    model = model.to(device)
    if not config.train_graph_encoder:
        for p in model.molecule_encoder.parameters():
            p.requires_grad = False
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=config.lr,
        weight_decay=config.weight_decay,
    )
    graph_batch = collate_graphs(seed.graphs).to(device)
    train_records = _representatives(
        seed.reactions_for_split("train"), config.one_per_product
    )
    r_idx, r_batch, cond = _context_tensors(seed, train_records, device=device)
    product_graph_idx = torch.tensor(
        [seed.graph_index[rec.products[0]] for rec in train_records],
        dtype=torch.long,
        device=device,
    )

    history: list[dict[str, float]] = []
    for epoch in range(1, config.epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        molecule_emb = model.encode_molecules(graph_batch)
        z_r = model.encode_contexts(molecule_emb[r_idx], r_batch, cond)
        z_p = model.encode_products(molecule_emb[product_graph_idx])
        sim = z_r @ z_p.T
        info = symmetric_infonce(sim, temperature=config.temperature)
        match = cross_modal_matching_loss(sim / config.temperature)
        loss = info + config.matching_weight * match
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
        row = {
            "epoch": epoch,
            "loss": float(loss.detach().cpu()),
            "info": float(info.detach().cpu()),
            "matching": float(match.detach().cpu()),
        }
        history.append(row)
        if verbose and (epoch == 1 or epoch % 25 == 0 or epoch == config.epochs):
            print(
                f"epoch {epoch:03d} loss={row['loss']:.4f} "
                f"info={row['info']:.4f}"
            )
    if checkpoint_path is not None:
        checkpoint_path = Path(checkpoint_path)
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "model_class": "ReactionMatchingModel",
                "reaction_config": model.config.to_dict(),
                "graph_config": model.molecule_encoder.config.to_dict(),
                "train_config": config.to_dict(),
                "state_dict": model.state_dict(),
                "history": history,
                "n_train_reactions": len(train_records),
                "train_policy": "one representative per product (max yield, deterministic tie-break)"
                if config.one_per_product
                else "all train reactions",
            },
            checkpoint_path,
        )
    return history


def load_reaction_checkpoint(path: str | Path) -> ReactionMatchingModel:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    graph = MolecularGraphEncoder(GraphEncoderConfig(**payload["graph_config"]))
    model = ReactionMatchingModel(
        graph, ReactionEncoderConfig(**payload["reaction_config"])
    )
    model.load_state_dict(payload["state_dict"])
    model.eval()
    return model
