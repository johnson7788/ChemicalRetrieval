"""Component ablation losses: shared trunk, local constraints, reaction and hard negatives."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import torch
from torch.nn import functional as F

from ..encoders.multimodal import MultimodalChemModel
from .alignment import AlignmentConfig
from .losses import cross_modal_matching_loss, symmetric_infonce
from .structure_constraints import StructuralConstraintModule


@dataclass
class AblationLossWeights:
    hard_negative_weight: float = 0.5
    hard_negative_margin: float = 0.1
    reaction_weight: float = 0.5
    reaction_temperature: float = 0.07
    reaction_matching_weight: float = 0.5

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def hard_negative_margin_loss(
    similarities: dict[str, torch.Tensor],
    anchor_indices: torch.Tensor,
    negative_indices: torch.Tensor,
    *,
    margin: float = 0.1,
) -> torch.Tensor:
    """Push same-entity positives above mined cross-modal hard negatives.

    This is for the cross-modal entity-matching objective. Same-scaffold
    pairs are valid positives for the similarity-retrieval task and are not
    used as negatives there.
    """

    if anchor_indices.numel() == 0:
        return torch.zeros((), dtype=next(iter(similarities.values())).dtype)
    terms = []
    for sim in similarities.values():
        positive = sim[anchor_indices, anchor_indices]
        negative = sim[anchor_indices, negative_indices]
        terms.append(F.relu(margin - positive + negative).mean())
    return torch.stack(terms).mean()


def ablation_loss(
    model: MultimodalChemModel,
    data,
    *,
    config: AlignmentConfig,
    constraint_module: StructuralConstraintModule | None = None,
    hard_pair_indices: tuple[torch.Tensor, torch.Tensor] | None = None,
    reaction_aux=None,
    reaction_batch=None,
    weights: AblationLossWeights | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute the alignment loss with all enabled ablation terms."""

    weights = weights or AblationLossWeights()
    batch = data.graph_batch
    z_s, graph_out = model.encode_structure_with_graph(
        batch, data.smiles_features
    )
    z_i = model.encode_image(data.images)
    z_d = model.encode_text(data.descriptions)
    z_n = model.encode_text(data.names)
    pairs = {
        "structure_image": z_s @ z_i.T,
        "structure_description": z_s @ z_d.T,
        "structure_name": z_s @ z_n.T,
        "image_description": z_i @ z_d.T,
        "image_name": z_i @ z_n.T,
    }
    info_terms = {
        name: symmetric_infonce(sim, temperature=config.temperature)
        for name, sim in pairs.items()
    }
    match_terms = {
        name: cross_modal_matching_loss(sim / config.temperature)
        for name, sim in pairs.items()
    }
    loss = sum(info_terms.values()) / len(info_terms)
    loss = loss + config.matching_weight * (
        sum(match_terms.values()) / len(match_terms)
    )
    parts: dict[str, float] = {
        "info_" + name: float(v.detach().cpu()) for name, v in info_terms.items()
    }
    parts["matching"] = float(
        sum(v.detach().cpu() for v in match_terms.values()) / len(match_terms)
    )

    if constraint_module is not None and config.use_constraints:
        text_target = F.normalize(z_d + z_n, dim=-1)
        constraint_out = constraint_module(
            graph_out,
            batch,
            z_i,
            text_target,
            attribute_targets=data.attribute_targets,
            scaffold_labels=data.scaffold_labels,
            weights=config.constraints,
        )
        loss = loss + config.constraint_loss_weight * constraint_out["loss"]
        parts["constraints"] = float(constraint_out["loss"].detach().cpu())
        for key, value in constraint_out.items():
            if key != "loss":
                parts["constraint_" + key] = float(value.detach().cpu())

    if hard_pair_indices is not None and weights.hard_negative_weight > 0:
        anchors, negatives = hard_pair_indices
        hard_loss = hard_negative_margin_loss(
            pairs, anchors, negatives, margin=weights.hard_negative_margin
        )
        loss = loss + weights.hard_negative_weight * hard_loss
        parts["hard_negatives"] = float(hard_loss.detach().cpu())

    if reaction_aux is not None and reaction_batch is not None and weights.reaction_weight > 0:
        r_mol = reaction_aux.encode_molecules(reaction_batch["graph_batch"])
        z_r = reaction_aux.encode_contexts(
            r_mol[reaction_batch["reactant_idx"]],
            reaction_batch["reactant_batch"],
            reaction_batch["conditions"],
        )
        z_p = reaction_aux.encode_products(r_mol[reaction_batch["product_idx"]])
        r_sim = z_r @ z_p.T
        r_info = symmetric_infonce(r_sim, temperature=weights.reaction_temperature)
        r_match = cross_modal_matching_loss(r_sim / weights.reaction_temperature)
        r_loss = r_info + weights.reaction_matching_weight * r_match
        loss = loss + weights.reaction_weight * r_loss
        parts["reaction"] = float(r_loss.detach().cpu())
        parts["reaction_info"] = float(r_info.detach().cpu())
        parts["reaction_matching"] = float(r_match.detach().cpu())

    parts["loss"] = float(loss.detach().cpu())
    return loss, parts
