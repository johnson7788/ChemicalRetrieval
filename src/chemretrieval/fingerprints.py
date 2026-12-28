"""Morgan fingerprint baseline and Tanimoto similarity utilities."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator

from .normalize import standardize_smiles


@dataclass(frozen=True)
class MorganConfig:
    radius: int = 2
    n_bits: int = 2048
    include_chirality: bool = True


class MorganEncoder:
    """Deterministic molecular fingerprint encoder (the baseline, not a GNN)."""

    def __init__(self, config: MorganConfig | None = None):
        self.config = config or MorganConfig()
        self._generator = rdFingerprintGenerator.GetMorganGenerator(
            radius=self.config.radius,
            fpSize=self.config.n_bits,
            includeChirality=self.config.include_chirality,
        )

    def encode_mol(self, mol: Chem.Mol) -> np.ndarray:
        bits = self._generator.GetFingerprintAsNumPy(mol)
        return np.asarray(bits, dtype=np.float32)

    def encode_smiles(self, smiles: str) -> np.ndarray:
        """Encode a SMILES after the project's canonicalization policy."""

        canonical = standardize_smiles(smiles)
        mol = Chem.MolFromSmiles(canonical)
        if mol is None:  # canonical SMILES should always be parseable
            raise ValueError(f"could not rebuild molecule for {canonical!r}")
        return self.encode_mol(mol)

    def encode_entities(self, entities) -> np.ndarray:
        rows = [self.encode_smiles(e.canonical_smiles) for e in entities]
        if not rows:
            return np.zeros((0, self.config.n_bits), dtype=np.float32)
        return np.stack(rows).astype(np.float32)


def tanimoto_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Tanimoto coefficient for binary (0/1) vectors."""

    a = np.asarray(a, dtype=np.float32).ravel()
    b = np.asarray(b, dtype=np.float32).ravel()
    if a.shape != b.shape:
        raise ValueError(f"fingerprint shapes differ: {a.shape} vs {b.shape}")
    inter = float(np.dot(a, b))
    union = float(a.sum() + b.sum() - inter)
    return inter / union if union > 0 else 0.0


def tanimoto_matrix(query: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    """Tanimoto of one binary query vector against each row of ``matrix``."""

    q = np.asarray(query, dtype=np.float32).ravel()
    m = np.asarray(matrix, dtype=np.float32)
    if m.ndim != 2 or m.shape[1] != q.shape[0]:
        raise ValueError(
            f"matrix shape {m.shape} is incompatible with query shape {q.shape}"
        )
    inter = m @ q
    union = m.sum(axis=1) + q.sum() - inter
    return np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)
