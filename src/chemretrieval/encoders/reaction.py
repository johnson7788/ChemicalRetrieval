"""Reaction-context encoder and molecule/reaction matching model."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F

from .graph import BatchGraphs, GraphEncoderConfig, MolecularGraphEncoder
from .text import TextEncoder


@dataclass
class ReactionEncoderConfig:
    graph_hidden_dim: int = 64
    condition_dim: int = 512
    condition_hidden_dim: int = 96
    output_dim: int = 64
    dropout: float = 0.1

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class ReactionContextEncoder(nn.Module):
    """Encode reactants + conditions; product is deliberately not an input."""

    def __init__(self, config: ReactionEncoderConfig | None = None):
        super().__init__()
        self.config = config or ReactionEncoderConfig()
        self.reactant_proj = nn.Sequential(
            nn.LayerNorm(self.config.graph_hidden_dim),
            nn.Linear(self.config.graph_hidden_dim, self.config.output_dim),
            nn.GELU(),
        )
        self.condition_encoder = TextEncoder(
            input_dim=self.config.condition_dim,
            hidden_dim=self.config.condition_hidden_dim,
            output_dim=self.config.output_dim,
            dropout=self.config.dropout,
        )
        self.fusion = nn.Sequential(
            nn.LayerNorm(self.config.output_dim * 2),
            nn.Linear(self.config.output_dim * 2, self.config.condition_hidden_dim),
            nn.GELU(),
            nn.Dropout(self.config.dropout),
            nn.Linear(self.config.condition_hidden_dim, self.config.output_dim),
        )

    def forward(
        self,
        reactant_embeddings: torch.Tensor,
        reactant_batch: torch.Tensor,
        condition_features: torch.Tensor,
    ) -> torch.Tensor:
        """"reactant_embeddings [N_reactants, D], batch [N_reactants] -> [B, output]."""

        batch_size = condition_features.shape[0]
        projected = self.reactant_proj(reactant_embeddings)
        pooled = torch.zeros(
            batch_size,
            self.config.output_dim,
            device=projected.device,
            dtype=projected.dtype,
        ).index_add_(0, reactant_batch, projected)
        counts = torch.bincount(reactant_batch, minlength=batch_size).clamp_min(1)
        pooled = pooled / counts.to(pooled.dtype).unsqueeze(1)
        cond = self.condition_encoder(condition_features)
        return F.normalize(self.fusion(torch.cat([pooled, cond], dim=-1)), dim=-1)


class ReactionMatchingModel(nn.Module):
    """Shared molecular encoder + reaction-context encoder for matching."""

    def __init__(
        self,
        molecule_encoder: MolecularGraphEncoder,
        config: ReactionEncoderConfig | None = None,
    ):
        super().__init__()
        self.config = config or ReactionEncoderConfig()
        self.molecule_encoder = molecule_encoder
        if self.molecule_encoder.config.hidden_dim != self.config.graph_hidden_dim:
            raise ValueError("graph encoder hidden_dim does not match ReactionEncoderConfig")
        self.product_proj = nn.Sequential(
            nn.LayerNorm(self.config.graph_hidden_dim),
            nn.Linear(self.config.graph_hidden_dim, self.config.condition_hidden_dim),
            nn.GELU(),
            nn.Dropout(self.config.dropout),
            nn.Linear(self.config.condition_hidden_dim, self.config.output_dim),
        )
        self.reaction_encoder = ReactionContextEncoder(self.config)

    def encode_molecules(self, batch: BatchGraphs) -> torch.Tensor:
        return self.molecule_encoder(batch)["mol_embedding"]

    def encode_products(self, molecule_embeddings: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.product_proj(molecule_embeddings), dim=-1)

    def encode_contexts(
        self,
        reactant_embeddings: torch.Tensor,
        reactant_batch: torch.Tensor,
        condition_features: torch.Tensor,
    ) -> torch.Tensor:
        return self.reaction_encoder(
            reactant_embeddings, reactant_batch, condition_features
        )
