"""Joint training of similarity ranking, local structure and knowledge tasks."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from ..dataset import Dataset
from ..encoders.graph import (
    BatchGraphs,
    GraphData,
    GraphEncoderConfig,
    GraphFeaturizer,
    MolecularGraphEncoder,
    collate_graphs,
)
from ..encoders.text import TextEncoder, hashing_text_features
from ..knowledge import KnowledgeStore
from ..normalize import scaffold_smiles
from .losses import multilabel_constraint_loss, symmetric_infonce
from .pretrain import seed_everything
from .structure_constraints import (
    ATTRIBUTE_ATOMIC_NUMBERS,
    structural_attribute_targets,
)
from ..encoders.graph import BOND_TYPE_NAMES, DEFAULT_FUNCTIONAL_GROUPS


@dataclass
class MultiTaskConfig:
    epochs: int = 300
    lr: float = 1e-3
    weight_decay: float = 1e-4
    similarity_weight: float = 1.0
    attribute_weight: float = 0.5
    knowledge_weight: float = 1.0
    similarity_temperature: float = 0.2
    knowledge_temperature: float = 0.07
    knowledge_dim: int = 512
    text_hidden_dim: int = 96
    seed: int = 42

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class MultiTaskData:
    entity_ids: list[str]
    graphs: list[GraphData]
    graph_batch: BatchGraphs
    attribute_targets: torch.Tensor
    knowledge_features: torch.Tensor
    scaffold_labels: torch.Tensor
    scaffold_names: list[str]


def build_multitask_data(
    dataset: Dataset,
    store: KnowledgeStore,
) -> MultiTaskData:
    graphs = GraphFeaturizer().featurize_entities(dataset.entities)
    attributes = structural_attribute_targets(graphs)
    missing = [e.entity_id for e in dataset.entities if store.get(e.entity_id) is None]
    if missing:
        raise ValueError(f"missing knowledge records: {missing[:5]}")
    texts = store.texts([e.entity_id for e in dataset.entities])
    features = torch.from_numpy(
        np.stack([hashing_text_features(t, dim=512) for t in texts]).astype(np.float32)
    )
    names = sorted(
        {scaffold_smiles(e.canonical_smiles) or "__ACYCLIC__" for e in dataset.entities}
    )
    name_idx = {name: i for i, name in enumerate(names)}
    labels = torch.tensor(
        [
            name_idx[scaffold_smiles(e.canonical_smiles) or "__ACYCLIC__"]
            for e in dataset.entities
        ],
        dtype=torch.long,
    )
    return MultiTaskData(
        entity_ids=[e.entity_id for e in dataset.entities],
        graphs=graphs,
        graph_batch=collate_graphs(graphs),
        attribute_targets=attributes,
        knowledge_features=features,
        scaffold_labels=labels,
        scaffold_names=names,
    )


def supervised_contrastive_loss(
    embeddings: torch.Tensor,
    labels: torch.Tensor,
    *,
    temperature: float = 0.2,
) -> torch.Tensor:
    """Supervised contrastive loss over in-batch same-scaffold positives."""

    if embeddings.ndim != 2 or labels.ndim != 1:
        raise ValueError("embeddings must be [B,D], labels [B]")
    b = embeddings.shape[0]
    sim = embeddings @ embeddings.T / temperature
    diag = torch.eye(b, dtype=torch.bool, device=embeddings.device)
    sim = sim.masked_fill(diag, float("-inf"))
    log_prob = sim.log_softmax(dim=-1)
    positives = (labels[:, None] == labels[None, :]) & ~diag
    counts = positives.sum(dim=1)
    valid = counts > 0
    if not valid.any():
        return torch.zeros((), device=embeddings.device, dtype=embeddings.dtype)
    # Do not multiply -inf diagonal entries by zero: mask them to 0 first.
    positive_log_prob = log_prob.masked_fill(~positives, 0.0).sum(dim=1)
    per_anchor = -positive_log_prob / counts.clamp_min(1)
    return per_anchor[valid].mean()


class MultiTaskChemModel(nn.Module):
    """Shared molecular graph encoder + similarity / attributes / knowledge heads."""

    def __init__(
        self,
        molecule_encoder: MolecularGraphEncoder,
        config: MultiTaskConfig | None = None,
    ):
        super().__init__()
        self.config = config or MultiTaskConfig()
        self.molecule_encoder = molecule_encoder
        hidden = molecule_encoder.config.hidden_dim
        self.similarity_proj = nn.Sequential(
            nn.LayerNorm(hidden),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
        )
        self.attribute_head = nn.Sequential(
            nn.LayerNorm(hidden),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, len(ATTRIBUTE_ATOMIC_NUMBERS) + len(BOND_TYPE_NAMES) + len(DEFAULT_FUNCTIONAL_GROUPS)),
        )
        self.knowledge_mol_proj = nn.Sequential(
            nn.LayerNorm(hidden),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
        )
        self.knowledge_text_encoder = TextEncoder(
            input_dim=self.config.knowledge_dim,
            hidden_dim=self.config.text_hidden_dim,
            output_dim=hidden,
            dropout=0.1,
        )

    @property
    def hidden_dim(self) -> int:
        return self.molecule_encoder.config.hidden_dim

    def encode_molecules(self, batch: BatchGraphs) -> torch.Tensor:
        return self.molecule_encoder(batch)["mol_embedding"]

    def similarity_embeddings(self, raw: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.similarity_proj(raw), dim=-1)

    def predict_attributes(self, raw: torch.Tensor) -> torch.Tensor:
        return self.attribute_head(raw)

    def knowledge_mol_embeddings(self, raw: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.knowledge_mol_proj(raw), dim=-1)

    def encode_knowledge(self, features: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.knowledge_text_encoder(features), dim=-1)


def multitask_loss(
    model: MultiTaskChemModel,
    data: MultiTaskData,
    indices: torch.Tensor | list[int],
    config: MultiTaskConfig,
) -> tuple[torch.Tensor, dict[str, float]]:
    indices = torch.as_tensor(indices, dtype=torch.long)
    batch = collate_graphs([data.graphs[int(i)] for i in indices])
    raw = model.encode_molecules(batch)
    sim_loss = supervised_contrastive_loss(
        model.similarity_embeddings(raw),
        data.scaffold_labels[indices],
        temperature=config.similarity_temperature,
    )
    attr_logits = model.predict_attributes(raw)
    attr_loss = multilabel_constraint_loss(attr_logits, data.attribute_targets[indices])
    k_mol = model.knowledge_mol_embeddings(raw)
    k_card = model.encode_knowledge(data.knowledge_features[indices])
    knowledge_loss = symmetric_infonce(
        k_mol @ k_card.T, temperature=config.knowledge_temperature
    )
    total = (
        config.similarity_weight * sim_loss
        + config.attribute_weight * attr_loss
        + config.knowledge_weight * knowledge_loss
    )
    return total, {
        "loss": float(total.detach().cpu()),
        "similarity": float(sim_loss.detach().cpu()),
        "attribute": float(attr_loss.detach().cpu()),
        "knowledge": float(knowledge_loss.detach().cpu()),
    }


def train_multitask(
    model: MultiTaskChemModel,
    data: MultiTaskData,
    train_indices: list[int],
    *,
    config: MultiTaskConfig,
    checkpoint_path: str | Path | None = None,
    verbose: bool = True,
) -> list[dict[str, float]]:
    seed_everything(config.seed)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.lr, weight_decay=config.weight_decay
    )
    history: list[dict[str, float]] = []
    for epoch in range(1, config.epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        loss, parts = multitask_loss(model, data, train_indices, config)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
        row = {"epoch": epoch, **parts}
        history.append(row)
        if verbose and (epoch == 1 or epoch % 25 == 0 or epoch == config.epochs):
            print(
                f"epoch {epoch:03d} loss={parts['loss']:.4f} "
                f"sim={parts['similarity']:.4f} attr={parts['attribute']:.4f} "
                f"knowledge={parts['knowledge']:.4f}"
            )
    if checkpoint_path is not None:
        checkpoint_path = Path(checkpoint_path)
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "model_class": "MultiTaskChemModel",
                "config": config.to_dict(),
                "graph_config": model.molecule_encoder.config.to_dict(),
                "state_dict": model.state_dict(),
                "history": history,
                "train_indices": list(train_indices),
            },
            checkpoint_path,
        )
    return history


@torch.no_grad()
def evaluate_multitask(
    model: MultiTaskChemModel,
    data: MultiTaskData,
    *,
    query_indices: list[int] | None = None,
) -> dict[str, Any]:
    """Evaluate all three task heads (by default on all 28 entities)."""

    model.eval()
    if query_indices is None:
        query_indices = list(range(len(data.entity_ids)))
    query_indices = list(query_indices)
    raw = model.encode_molecules(data.graph_batch)
    sim_emb = model.similarity_embeddings(raw)
    k_mol = model.knowledge_mol_embeddings(raw)
    k_card = model.encode_knowledge(data.knowledge_features)
    attr_logits = model.predict_attributes(raw)

    # similarity retrieval: same-scaffold multi-positive, exclude self
    sim = sim_emb @ sim_emb.T
    sim = sim.clone()
    sim.fill_diagonal_(float("-inf"))
    order = sim.argsort(dim=-1, descending=True)
    recalls = {1: [], 5: [], 10: []}
    mrr = []
    for i in query_indices:
        rel = (data.scaffold_labels == data.scaffold_labels[i])
        rel[i] = False
        if not rel.any():
            continue
        row = order[i]
        for k in recalls:
            recalls[k].append(float(rel[row[:k]].sum().item() / rel.sum().item()))
        first = next(j for j, idx in enumerate(row.tolist()) if bool(rel[idx]))
        mrr.append(1.0 / (first + 1))
    n_sim = len(mrr)
    sim_metrics = {
        "n_queries": n_sim,
        "recall@1": round(sum(recalls[1]) / n_sim, 6) if n_sim else None,
        "recall@5": round(sum(recalls[5]) / n_sim, 6) if n_sim else None,
        "recall@10": round(sum(recalls[10]) / n_sim, 6) if n_sim else None,
        "mrr": round(sum(mrr) / n_sim, 6) if n_sim else None,
    }

    # local attribute metrics: all 25 continuous/binary attributes
    attr_prob = torch.sigmoid(attr_logits)
    group_offset = len(ATTRIBUTE_ATOMIC_NUMBERS) + len(BOND_TYPE_NAMES)
    attr_probs = attr_prob[query_indices, group_offset:]
    attr_true = data.attribute_targets[query_indices, group_offset:]
    binary_pred = attr_probs >= 0.5
    binary_true = attr_true >= 0.5
    tp = (binary_pred & binary_true).sum().item()
    fp = (binary_pred & ~binary_true).sum().item()
    fn = (~binary_pred & binary_true).sum().item()
    f1 = 2 * tp / max(1, 2 * tp + fp + fn)
    attr_metrics = {
        "all_attribute_mae": round(
            float((attr_prob[query_indices] - data.attribute_targets[query_indices]).abs().mean()),
            6,
        ),
        "functional_group_accuracy": round(float((binary_pred == binary_true).float().mean()), 6),
        "functional_group_f1": round(f1, 6),
        "n_entities": len(query_indices),
    }

    # knowledge retrieval: molecule -> its own knowledge card among all 28
    ksim = k_mol @ k_card.T
    korder = ksim.argsort(dim=-1, descending=True)
    kranks = [
        (korder[i].tolist().index(i) + 1) for i in query_indices
    ]
    n_k = len(kranks)
    knowledge_metrics = {
        "n_queries": len(query_indices),
        "gallery_size": len(data.entity_ids),
        "recall@1": round(sum(r <= 1 for r in kranks) / n_k, 6),
        "recall@5": round(sum(r <= 5 for r in kranks) / n_k, 6),
        "recall@10": round(sum(r <= 10 for r in kranks) / n_k, 6),
        "mrr": round(sum(1.0 / r for r in kranks) / n_k, 6),
    }
    return {
        "similarity_retrieval": sim_metrics,
        "local_structure": attr_metrics,
        "knowledge_retrieval": knowledge_metrics,
        "knowledge_ranks": kranks,
        "attribute_logits_shape": list(attr_logits.shape),
    }
