"""Fixed-candidate reranking losses, scorer and metric helpers."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import torch
from torch import nn

from .pretrain import seed_everything


@dataclass
class RerankConfig:
    loss: str = "triplet"  # triplet | listwise
    epochs: int = 300
    hidden_dim: int = 32
    lr: float = 1e-3
    weight_decay: float = 1e-4
    margin: float = 0.1
    seed: int = 42

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class PairwiseScorer(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int = 32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        # features [Q, K, F] -> scores [Q, K]
        return self.net(features).squeeze(-1)


def triplet_ranking_loss(
    scores: torch.Tensor,
    labels: torch.Tensor,
    *,
    margin: float = 0.1,
) -> torch.Tensor:
    """All positive-negative triplets in a fixed candidate list per query.

    ``labels`` is boolean [Q, K]. For each valid (positive, negative) pair:
    max(0, margin - (s_pos - s_neg)).
    """

    pos = labels.bool()
    neg = ~pos
    pos_scores = scores.unsqueeze(2)  # [Q,K,1]
    neg_scores = scores.unsqueeze(1)  # [Q,1,K]
    pair_mask = pos.unsqueeze(2) & neg.unsqueeze(1)
    hinge = torch.clamp(margin - (pos_scores - neg_scores), min=0.0)
    if not pair_mask.any():
        return torch.zeros((), device=scores.device, dtype=scores.dtype)
    return hinge[pair_mask].mean()


def listwise_ranking_loss(scores: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """Multi-positive ListNet-style softmax log-likelihood per query."""

    pos = labels.float()
    counts = pos.sum(dim=-1, keepdim=True).clamp_min(1.0)
    target = pos / counts
    log_probs = torch.log_softmax(scores, dim=-1)
    return -(target * log_probs).sum(dim=-1).mean()


def ranking_metrics(scores: torch.Tensor, labels: torch.Tensor) -> dict[str, float]:
    """Top-1 accuracy, Recall@1/5/10 and MRR for multi-positive relevance."""

    order = scores.argsort(dim=-1, descending=True)
    q = scores.shape[0]
    top1_hits = 0
    recalls = {1: [], 5: [], 10: []}
    mrrs = []
    for i in range(q):
        rel = labels[i].bool()
        if not rel.any():
            continue
        ranked = order[i]
        top1_hits += int(rel[ranked[0]].item())
        for k in recalls:
            recalls[k].append(rel[ranked[:k]].sum().item() / rel.sum().item())
        first = next(
            j for j, idx in enumerate(ranked.tolist()) if rel[idx].item()
        )
        mrrs.append(1.0 / (first + 1))
    n = len(mrrs)
    return {
        "n_queries": n,
        "top1_accuracy": round(top1_hits / n, 6) if n else None,
        "recall@1": round(sum(recalls[1]) / n, 6) if n else None,
        "recall@5": round(sum(recalls[5]) / n, 6) if n else None,
        "recall@10": round(sum(recalls[10]) / n, 6) if n else None,
        "mrr": round(sum(mrrs) / n, 6) if n else None,
    }


def train_scorer(
    train_features: torch.Tensor,
    train_labels: torch.Tensor,
    *,
    config: RerankConfig,
) -> tuple[PairwiseScorer, list[float]]:
    seed_everything(config.seed)
    model = PairwiseScorer(train_features.shape[-1], config.hidden_dim)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.lr, weight_decay=config.weight_decay
    )
    history: list[float] = []
    for epoch in range(config.epochs):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        scores = model(train_features)
        if config.loss == "triplet":
            loss = triplet_ranking_loss(scores, train_labels, margin=config.margin)
        elif config.loss == "listwise":
            loss = listwise_ranking_loss(scores, train_labels)
        else:
            raise ValueError("config.loss must be triplet or listwise")
        loss.backward()
        optimizer.step()
        history.append(float(loss.detach().cpu()))
    model.eval()
    return model, history
