"""Contrastive, cross-modal matching and structural-constraint losses."""

from __future__ import annotations

import torch
from torch.nn import functional as F


def symmetric_infonce(
    similarity_matrix: torch.Tensor,
    *,
    temperature: float = 0.07,
) -> torch.Tensor:
    """Symmetric in-batch InfoNCE over an [B, B] similarity matrix.

    Row i is paired with column i; every other column is a negative.
    """

    if similarity_matrix.ndim != 2 or similarity_matrix.shape[0] != similarity_matrix.shape[1]:
        raise ValueError("similarity_matrix must be square [B, B]")
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    batch = similarity_matrix.shape[0]
    targets = torch.arange(batch, device=similarity_matrix.device)
    logits = similarity_matrix / temperature
    return 0.5 * (
        F.cross_entropy(logits, targets)
        + F.cross_entropy(logits.transpose(0, 1), targets)
    )


def cross_modal_matching_loss(
    similarity_matrix: torch.Tensor,
    *,
    pos_weight: float = 1.0,
) -> torch.Tensor:
    """Binary matching loss: diagonal is positive, all off-diagonals negatives."""

    if similarity_matrix.ndim != 2 or similarity_matrix.shape[0] != similarity_matrix.shape[1]:
        raise ValueError("similarity_matrix must be square [B, B]")
    batch = similarity_matrix.shape[0]
    labels = torch.eye(batch, device=similarity_matrix.device, dtype=similarity_matrix.dtype)
    weight = torch.tensor(pos_weight, device=similarity_matrix.device, dtype=similarity_matrix.dtype)
    return F.binary_cross_entropy_with_logits(
        similarity_matrix, labels, pos_weight=weight
    )


def anchored_infonce(
    anchors: torch.Tensor,
    candidates: torch.Tensor,
    targets: torch.Tensor,
    *,
    temperature: float = 0.07,
) -> torch.Tensor:
    """InfoNCE for local anchors (atoms/bonds/groups/scaffold) vs global embeddings.

    ``anchors`` is [M, D], ``candidates`` is [B, D] and ``targets`` is [M]
    containing the matching graph index in the batch. Multiple anchors can
    share one target (there are many atoms per molecule).
    """

    if anchors.ndim != 2 or candidates.ndim != 2:
        raise ValueError("anchors and candidates must be 2-D")
    if anchors.shape[1] != candidates.shape[1]:
        raise ValueError("anchor and candidate dimensions differ")
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    if anchors.shape[0] == 0:
        return torch.zeros((), device=anchors.device, dtype=anchors.dtype)
    logits = anchors @ candidates.transpose(0, 1) / temperature
    return F.cross_entropy(logits, targets.long())


def multilabel_constraint_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
) -> torch.Tensor:
    """Binary structural-attribute constraint (e.g. atom/bond/group presence)."""

    if logits.shape != targets.shape:
        raise ValueError(f"shape mismatch: {tuple(logits.shape)} vs {tuple(targets.shape)}")
    return F.binary_cross_entropy_with_logits(logits, targets)
