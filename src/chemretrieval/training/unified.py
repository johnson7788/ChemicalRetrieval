"""ChemRetrieval-FM: one checkpoint for cross-modal, similarity, attribute,
knowledge and reaction matching tasks.

This class subclasses the multimodal backbone and adds only task heads plus a
reaction-context encoder. All modalities share the same 96-d normalized space.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F

from ..encoders.graph import GraphEncoderConfig, MolecularGraphEncoder
from ..encoders.multimodal import MultimodalChemModel, MultimodalConfig
from ..encoders.reaction import ReactionContextEncoder, ReactionEncoderConfig
from .losses import (
    cross_modal_matching_loss,
    multilabel_constraint_loss,
    symmetric_infonce,
)
from .multitask import supervised_contrastive_loss


@dataclass
class UnifiedConfig:
    epochs: int = 300
    lr: float = 1e-3
    weight_decay: float = 1e-4
    seed: int = 42
    device: str = "cpu"
    cross_modal_weight: float = 1.0
    matching_weight: float = 0.5
    similarity_weight: float = 0.3
    attribute_weight: float = 0.5
    knowledge_weight: float = 0.5
    reaction_weight: float = 0.3
    cross_modal_temperature: float = 0.07
    similarity_temperature: float = 0.2
    knowledge_temperature: float = 0.07
    reaction_temperature: float = 0.07
    reaction_matching_weight: float = 0.5

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class ChemRetrievalFM(MultimodalChemModel):
    """Single-checkpoint unified chemical retrieval model."""

    def __init__(
        self,
        structure_encoder: MolecularGraphEncoder,
        multimodal_config: MultimodalConfig | None = None,
        *,
        attr_dim: int = 25,
        condition_dim: int = 512,
        condition_hidden_dim: int = 96,
    ):
        cfg = multimodal_config or MultimodalConfig(
            encoder_dim=structure_encoder.config.hidden_dim
        )
        super().__init__(structure_encoder, cfg)
        dim = self.embedding_dim
        self.attribute_head = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, 64),
            nn.GELU(),
            nn.Linear(64, attr_dim),
        )
        self.reaction_encoder = ReactionContextEncoder(
            ReactionEncoderConfig(
                graph_hidden_dim=dim,
                condition_dim=condition_dim,
                condition_hidden_dim=condition_hidden_dim,
                output_dim=dim,
            )
        )

    # --- methods used by existing evaluators and reaction metrics ------------
    def encode_molecules(self, batch) -> torch.Tensor:
        return self.encode_structure(batch)

    def encode_contexts(
        self,
        reactant_embeddings: torch.Tensor,
        reactant_batch: torch.Tensor,
        condition_features: torch.Tensor,
    ) -> torch.Tensor:
        return self.reaction_encoder(
            reactant_embeddings, reactant_batch, condition_features
        )

    def encode_products(self, molecule_embeddings: torch.Tensor) -> torch.Tensor:
        # Structure embeddings are already in the shared normalized space.
        return molecule_embeddings

    def similarity_embeddings(self, raw: torch.Tensor) -> torch.Tensor:
        return raw

    def knowledge_mol_embeddings(self, raw: torch.Tensor) -> torch.Tensor:
        return raw

    def encode_knowledge(self, features: torch.Tensor) -> torch.Tensor:
        # knowledge cards use the same text tower and shared trunk as names.
        return self.encode_text(features)

    def predict_attributes(self, raw: torch.Tensor) -> torch.Tensor:
        return self.attribute_head(raw)


def unified_loss(
    model: ChemRetrievalFM,
    alignment_data,
    *,
    attribute_targets: torch.Tensor,
    knowledge_features: torch.Tensor,
    scaffold_labels: torch.Tensor,
    reaction_batch: dict[str, torch.Tensor] | None,
    config: UnifiedConfig,
) -> tuple[torch.Tensor, dict[str, float]]:
    """All five task losses for one shared checkpoint."""

    batch = alignment_data.graph_batch
    z_s, _ = model.encode_structure_with_graph(
        batch, alignment_data.smiles_features
    )
    z_i = model.encode_image(alignment_data.images)
    z_d = model.encode_text(alignment_data.descriptions)
    z_n = model.encode_text(alignment_data.names)
    pairs = {
        "structure_image": z_s @ z_i.T,
        "structure_description": z_s @ z_d.T,
        "structure_name": z_s @ z_n.T,
        "image_description": z_i @ z_d.T,
        "image_name": z_i @ z_n.T,
    }
    info_terms = {
        name: symmetric_infonce(sim, temperature=config.cross_modal_temperature)
        for name, sim in pairs.items()
    }
    match_terms = {
        name: cross_modal_matching_loss(sim / config.cross_modal_temperature)
        for name, sim in pairs.items()
    }
    cross_loss = sum(info_terms.values()) / len(info_terms)
    cross_loss = cross_loss + config.matching_weight * (
        sum(match_terms.values()) / len(match_terms)
    )

    sim_loss = supervised_contrastive_loss(
        z_s, scaffold_labels, temperature=config.similarity_temperature
    )
    attr_logits = model.predict_attributes(z_s)
    attr_loss = multilabel_constraint_loss(attr_logits, attribute_targets)
    k_card = model.encode_knowledge(knowledge_features)
    knowledge_loss = symmetric_infonce(
        z_s @ k_card.T, temperature=config.knowledge_temperature
    )

    parts: dict[str, float] = {
        "cross_modal": float(cross_loss.detach().cpu()),
        "similarity": float(sim_loss.detach().cpu()),
        "attribute": float(attr_loss.detach().cpu()),
        "knowledge": float(knowledge_loss.detach().cpu()),
    }
    total = config.cross_modal_weight * cross_loss
    total = total + config.similarity_weight * sim_loss
    total = total + config.attribute_weight * attr_loss
    total = total + config.knowledge_weight * knowledge_loss

    if reaction_batch is not None and config.reaction_weight > 0:
        r_emb = model.encode_molecules(reaction_batch["graph_batch"])
        z_r = model.encode_contexts(
            r_emb[reaction_batch["reactant_idx"]],
            reaction_batch["reactant_batch"],
            reaction_batch["conditions"],
        )
        # product embeddings are the shared structure embeddings directly
        z_p = r_emb[reaction_batch["product_idx"]]
        sim_r = z_r @ z_p.T
        r_info = symmetric_infonce(sim_r, temperature=config.reaction_temperature)
        r_match = cross_modal_matching_loss(sim_r / config.reaction_temperature)
        r_loss = r_info + config.reaction_matching_weight * r_match
        total = total + config.reaction_weight * r_loss
        parts["reaction"] = float(r_loss.detach().cpu())

    parts["loss"] = float(total.detach().cpu())
    return total, parts


@torch.no_grad()
def evaluate_unified(
    model: ChemRetrievalFM,
    all_multitask_data,
    alignment_test,
    alignment_val,
    gallery_alignment,
    reaction_seed,
    *,
    test_indices: list[int],
    val_indices: list[int],
) -> dict[str, Any]:
    """Evaluate all task families from one checkpoint."""

    from .multitask import evaluate_multitask
    from .reaction_matching import product_to_reaction_metrics, reaction_metrics

    model.eval()
    multitask_all = evaluate_multitask(model, all_multitask_data)
    multitask_test = evaluate_multitask(
        model, all_multitask_data, query_indices=test_indices
    )
    multitask_val = evaluate_multitask(
        model, all_multitask_data, query_indices=val_indices
    )
    from .alignment import evaluate_alignment_gallery

    cross_test = evaluate_alignment_gallery(model, alignment_test, gallery_alignment)
    cross_val = evaluate_alignment_gallery(model, alignment_val, gallery_alignment)
    reaction_test = reaction_metrics(model, reaction_seed, "test")
    reaction_val = reaction_metrics(model, reaction_seed, "val")
    product_to_reaction_test = product_to_reaction_metrics(model, reaction_seed, "test")
    product_to_reaction_val = product_to_reaction_metrics(model, reaction_seed, "val")
    return {
        "similarity_and_attributes_and_knowledge": {
            "all28": multitask_all,
            "val": multitask_val,
            "test": multitask_test,
        },
        "cross_modal": {"val": cross_val, "test": cross_test},
        "reaction": {
            "val": reaction_val,
            "test": reaction_test,
            "product_to_reaction_val": product_to_reaction_val,
            "product_to_reaction_test": product_to_reaction_test,
        },
    }


def save_unified_checkpoint(
    path: str | Path,
    model: ChemRetrievalFM,
    config: UnifiedConfig,
    *,
    extra: dict[str, Any] | None = None,
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_class": "ChemRetrievalFM",
            "structure_model_config": model.structure_encoder.config.to_dict(),
            "multimodal_config": model.config.to_dict(),
            "attr_dim": model.attribute_head[-1].out_features,
            "config": config.to_dict(),
            "state_dict": model.state_dict(),
            "extra": extra or {},
        },
        path,
    )


def load_unified_checkpoint(path: str | Path) -> tuple[ChemRetrievalFM, dict[str, Any]]:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    structure = MolecularGraphEncoder(
        GraphEncoderConfig(**payload["structure_model_config"])
    )
    model = ChemRetrievalFM(
        structure,
        MultimodalConfig(**payload["multimodal_config"]),
        attr_dim=payload["attr_dim"],
    )
    model.load_state_dict(payload["state_dict"])
    model.eval()
    return model, payload
