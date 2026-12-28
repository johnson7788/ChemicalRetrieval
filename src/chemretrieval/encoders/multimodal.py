"""Structure + image + text encoders sharing one lightweight fusion trunk."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F

from .graph import BatchGraphs, GraphEncoderConfig, MolecularGraphEncoder
from .image import StructureImageEncoder
from .text import TextEncoder


@dataclass
class MultimodalConfig:
    encoder_dim: int = 64
    text_input_dim: int = 512
    text_hidden_dim: int = 96
    image_hidden_dim: int = 96
    adapter_dim: int = 96
    shared_hidden_dim: int = 128
    dropout: float = 0.1
    shared_trunk: bool = True

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class ModalityAdapter(nn.Module):
    """A small per-modality adapter into the shared fusion space."""

    def __init__(self, input_dim: int, output_dim: int, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, output_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class SharedFusionTrunk(nn.Module):
    """Shared residual MLP applied identically to every modality token."""

    def __init__(self, dim: int, hidden_dim: int = 128, dropout: float = 0.1):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, dim)
        self.dropout = dropout

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.norm(x)
        z = self.fc2(F.dropout(F.gelu(self.fc1(z)), p=self.dropout, training=self.training))
        return F.normalize(x + z, dim=-1)


class MultimodalChemModel(nn.Module):
    """Three modality encoders, lightweight adapters and one shared trunk."""

    def __init__(
        self,
        structure_encoder: MolecularGraphEncoder,
        config: MultimodalConfig | None = None,
    ):
        super().__init__()
        self.config = config or MultimodalConfig()
        self.structure_encoder = structure_encoder
        graph_dim = self.structure_encoder.config.hidden_dim
        if graph_dim != self.config.encoder_dim:
            raise ValueError(
                f"structure encoder dim {graph_dim} != config.encoder_dim {self.config.encoder_dim}"
            )
        self.text_encoder = TextEncoder(
            input_dim=self.config.text_input_dim,
            hidden_dim=self.config.text_hidden_dim,
            output_dim=self.config.encoder_dim,
            dropout=self.config.dropout,
        )
        self.image_encoder = StructureImageEncoder(
            output_dim=self.config.encoder_dim,
            hidden_dim=self.config.image_hidden_dim,
            dropout=self.config.dropout,
        )
        self.adapters = nn.ModuleDict(
            {
                "structure": ModalityAdapter(
                    self.config.encoder_dim, self.config.adapter_dim, self.config.dropout
                ),
                "image": ModalityAdapter(
                    self.config.encoder_dim, self.config.adapter_dim, self.config.dropout
                ),
                "text": ModalityAdapter(
                    self.config.encoder_dim, self.config.adapter_dim, self.config.dropout
                ),
            }
        )
        if self.config.shared_trunk:
            self.shared_trunk = SharedFusionTrunk(
                self.config.adapter_dim,
                hidden_dim=self.config.shared_hidden_dim,
                dropout=self.config.dropout,
            )
        else:
            # Ablation: no parameter sharing between modalities. Each modality
            # gets its own trunk with the same architecture and capacity.
            self.shared_trunk = None
            self.independent_trunks = nn.ModuleDict(
                {
                    modality: SharedFusionTrunk(
                        self.config.adapter_dim,
                        hidden_dim=self.config.shared_hidden_dim,
                        dropout=self.config.dropout,
                    )
                    for modality in ("structure", "image", "text")
                }
            )

    @property
    def embedding_dim(self) -> int:
        return self.config.adapter_dim

    def _project(self, modality: str, raw: torch.Tensor) -> torch.Tensor:
        if self.config.shared_trunk:
            return self.shared_trunk(self.adapters[modality](raw))
        return self.independent_trunks[modality](self.adapters[modality](raw))

    def encode_structure_with_graph(
        self,
        batch: BatchGraphs,
        smiles_features: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        graph_out = self.structure_encoder(batch, smiles_features)
        z = self._project("structure", graph_out["mol_embedding"])
        return z, graph_out

    def encode_structure(
        self,
        batch: BatchGraphs,
        smiles_features: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self.encode_structure_with_graph(batch, smiles_features)[0]

    def encode_image(self, images: torch.Tensor) -> torch.Tensor:
        return self._project("image", self.image_encoder(images))

    def encode_text(self, features: torch.Tensor) -> torch.Tensor:
        return self._project("text", self.text_encoder(features))
