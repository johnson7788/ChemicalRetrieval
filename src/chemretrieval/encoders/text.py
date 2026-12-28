"""Lightweight deterministic text featurization and a trainable text encoder."""

from __future__ import annotations

import hashlib
import re
from typing import Iterable

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def _hash_bucket(token: str, dim: int) -> int:
    digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "little") % dim


def hashing_text_features(
    text: str,
    *,
    dim: int = 512,
    ngram_range: tuple[int, int] = (3, 5),
    lowercase: bool = True,
    include_word_tokens: bool = True,
) -> np.ndarray:
    """Deterministic hashed character n-gram + word bag features.

    The vector uses sublinear term frequency followed by L2 normalization, so
    ``dim`` does not depend on a fitted vocabulary. It is a lightweight text
    encoder baseline for the prototype, not a pretrained language model.
    """

    if dim < 1:
        raise ValueError("dim must be >= 1")
    value = text.lower() if lowercase else text
    counts: dict[int, float] = {}
    tokens: list[str] = []
    if include_word_tokens:
        tokens.extend(re.findall(r"[a-z0-9]+", value))
    lo, hi = ngram_range
    for n in range(lo, hi + 1):
        for i in range(max(0, len(value) - n + 1)):
            tokens.append(value[i : i + n])
    for token in tokens:
        bucket = _hash_bucket(token, dim)
        counts[bucket] = counts.get(bucket, 0.0) + 1.0
    vec = np.zeros(dim, dtype=np.float32)
    for bucket, count in counts.items():
        vec[bucket] = np.log1p(count)
    norm = float(np.linalg.norm(vec))
    if norm > 0:
        vec /= norm
    return vec


def smiles_character_features(smiles: str, dim: int = 256) -> np.ndarray:
    """Hashed character features for a SMILES string (case is preserved)."""

    return hashing_text_features(
        smiles,
        dim=dim,
        ngram_range=(2, 4),
        lowercase=False,
        include_word_tokens=False,
    )


def featurize_texts(
    texts: Iterable[str],
    *,
    dim: int = 512,
) -> torch.Tensor:
    rows = [hashing_text_features(text, dim=dim) for text in texts]
    if not rows:
        return torch.zeros((0, dim), dtype=torch.float32)
    return torch.from_numpy(np.stack(rows).astype(np.float32))


class TextEncoder(nn.Module):
    """Trainable MLP over hashed text features."""

    def __init__(
        self,
        input_dim: int = 512,
        hidden_dim: int = 96,
        output_dim: int = 64,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.net(features)
