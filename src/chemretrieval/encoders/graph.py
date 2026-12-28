"""Molecular graph featurization and a compact message-passing encoder.

The encoder returns BOTH atom-level embeddings and a graph-level vector. It
supports optional SMILES character features and optional 3D coordinates so
their contribution can be ablated without changing the rest of the model.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Iterable, Sequence

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem
from rdkit.Chem.Scaffolds import MurckoScaffold

RDLogger.DisableLog("rdApp.*")

# Atom-type and bond-type vocabularies. Mask tokens are appended to both.
ATOMIC_NUMBERS = (1, 6, 7, 8, 9, 15, 16, 17, 35, 53)
UNKNOWN_ATOM_TYPE = len(ATOMIC_NUMBERS)
MASK_ATOM_TYPE = UNKNOWN_ATOM_TYPE + 1
NUM_ATOM_TYPES = MASK_ATOM_TYPE + 1
ATOM_TYPE_INDEX = {z: i for i, z in enumerate(ATOMIC_NUMBERS)}

BOND_TYPE_NAMES = ("SINGLE", "DOUBLE", "TRIPLE", "AROMATIC")
BOND_TYPE_INDEX = {name: i for i, name in enumerate(BOND_TYPE_NAMES)}
UNKNOWN_BOND_TYPE = len(BOND_TYPE_NAMES)
MASK_BOND_TYPE = UNKNOWN_BOND_TYPE + 1
NUM_BOND_TYPES = MASK_BOND_TYPE + 1

ATOM_FEATURE_DIM = 27
BOND_FEATURE_DIM = 9

# Common functional groups used as local structural constraints.
DEFAULT_FUNCTIONAL_GROUPS: dict[str, str] = {
    "hydroxyl": "[OX2H]",
    "carboxyl": "[CX3](=O)[OX2H1]",
    "carbonyl": "[CX3]=[OX1]",
    "primary_amine": "[NX3;H2;!$(NC=O)]",
    "amide": "[NX3][CX3](=[OX1])",
    "ester": "[CX3](=[OX1])[OX2][#6]",
    "ether": "[OD2]([#6])[#6]",
    "benzene_ring": "c1ccccc1",
    "nitrile": "C#N",
    "nitro": "[NX3+](=O)[O-]",
    "halogen": "[F,Cl,Br,I]",
    "alkene": "C=C",
}


def _one_hot(index: int, length: int) -> list[float]:
    vec = [0.0] * length
    if 0 <= index < length:
        vec[index] = 1.0
    return vec


def _atom_features(atom: Chem.Atom) -> list[float]:
    degree = min(atom.GetDegree(), 5)
    feats = _one_hot(degree, 6)
    feats.append(float(np.clip(atom.GetFormalCharge(), -2, 2)) / 2.0)
    feats.append(float(atom.GetIsAromatic()))
    feats += _one_hot(min(atom.GetTotalNumHs(), 4), 5)
    hyb_names = {
        "UNSPECIFIED": 0,
        "S": 1,
        "SP": 2,
        "SP2": 3,
        "SP3": 4,
        "SP3D": 5,
        "SP3D2": 6,
    }
    hyb = str(atom.GetHybridization())
    feats += _one_hot(hyb_names.get(hyb, 7), 8)
    chiral_names = {
        "CHI_UNSPECIFIED": 0,
        "CHI_TETRAHEDRAL_CW": 1,
        "CHI_TETRAHEDRAL_CCW": 2,
    }
    feats += _one_hot(chiral_names.get(str(atom.GetChiralTag()), 3), 4)
    feats.append(float(atom.IsInRing()))
    feats.append(min(atom.GetNumRadicalElectrons(), 2) / 2.0)
    assert len(feats) == ATOM_FEATURE_DIM, len(feats)
    return feats


def _bond_features(bond: Chem.Bond) -> list[float]:
    feats = [float(bond.GetIsConjugated()), float(bond.IsInRing())]
    stereo_names = {
        "STEREONONE": 0,
        "STEREOANY": 1,
        "STEREOZ": 2,
        "STEREOE": 3,
        "STEREOCIS": 4,
        "STEREOTRANS": 5,
    }
    feats += _one_hot(stereo_names.get(str(bond.GetStereo()), 6), 7)
    assert len(feats) == BOND_FEATURE_DIM, len(feats)
    return feats


def _bond_type_index(bond: Chem.Bond) -> int:
    name = str(bond.GetBondType()).split(".")[-1]
    return BOND_TYPE_INDEX.get(name, UNKNOWN_BOND_TYPE)


def compute_3d_coords(mol: Chem.Mol, *, seed: int = 42) -> torch.Tensor | None:
    """Return centered heavy-atom coordinates or None if embedding fails."""

    if mol.GetNumConformers() > 0:
        conf = mol.GetConformer()
        coords = np.asarray(conf.GetPositions(), dtype=np.float32)
        return torch.from_numpy(coords - coords.mean(axis=0))
    molh = Chem.AddHs(mol)
    params = AllChem.ETKDGv3()
    params.randomSeed = int(seed)
    params.numThreads = 1
    code = AllChem.EmbedMolecule(molh, params)
    if code != 0:
        params.useRandomCoords = True
        params.maxIterations = 200
        code = AllChem.EmbedMolecule(molh, params)
    if code != 0:
        return None
    try:
        AllChem.MMFFOptimizeMolecule(molh, maxIters=100)
    except Exception:
        pass
    conf = molh.GetConformer()
    coords = np.asarray(
        [list(conf.GetAtomPosition(i)) for i in range(mol.GetNumAtoms())],
        dtype=np.float32,
    )
    return torch.from_numpy(coords - coords.mean(axis=0))


@dataclass
class GraphData:
    atom_type: torch.Tensor
    atom_features: torch.Tensor
    edge_index: torch.Tensor
    bond_type: torch.Tensor
    bond_features: torch.Tensor
    bond_index: torch.Tensor
    smiles: str
    entity_id: str | None = None
    coords: torch.Tensor | None = None
    scaffold_mask: torch.Tensor | None = None
    functional_groups: dict[int, torch.Tensor] = field(default_factory=dict)

    def __len__(self) -> int:
        return int(self.atom_type.shape[0])


@dataclass
class BatchGraphs:
    atom_type: torch.Tensor
    atom_features: torch.Tensor
    edge_index: torch.Tensor
    bond_type: torch.Tensor
    bond_features: torch.Tensor
    bond_index: torch.Tensor
    batch: torch.Tensor
    num_graphs: int
    smiles: list[str]
    coords: torch.Tensor | None = None
    scaffold_mask: torch.Tensor | None = None
    group_anchors: list[tuple[int, torch.Tensor]] = field(default_factory=list)

    def to(self, device: torch.device | str) -> "BatchGraphs":
        def move(x):
            return x.to(device) if isinstance(x, torch.Tensor) else x

        return BatchGraphs(
            atom_type=move(self.atom_type),
            atom_features=move(self.atom_features),
            edge_index=move(self.edge_index),
            bond_type=move(self.bond_type),
            bond_features=move(self.bond_features),
            bond_index=move(self.bond_index),
            batch=move(self.batch),
            num_graphs=self.num_graphs,
            smiles=self.smiles,
            coords=move(self.coords),
            scaffold_mask=move(self.scaffold_mask),
            group_anchors=[(g, move(nodes)) for g, nodes in self.group_anchors],
        )


def _scaffold_atom_mask(mol: Chem.Mol) -> torch.Tensor:
    scaffold = MurckoScaffold.GetScaffoldForMol(mol)
    mask = torch.zeros(mol.GetNumAtoms(), dtype=torch.bool)
    if scaffold is None or scaffold.GetNumAtoms() == 0:
        return mask
    try:
        matches = mol.GetSubstructMatches(scaffold, uniquify=False)
    except Exception:
        matches = ()
    for match in matches:
        for atom_idx in match:
            mask[atom_idx] = True
    return mask


def _functional_group_anchors(
    mol: Chem.Mol,
    group_smarts: dict[str, str],
) -> dict[int, torch.Tensor]:
    anchors: dict[int, torch.Tensor] = {}
    for group_id, (_, smarts) in enumerate(group_smarts.items()):
        pattern = Chem.MolFromSmarts(smarts)
        if pattern is None:
            continue
        matches = mol.GetSubstructMatches(pattern)
        if not matches:
            continue
        member = torch.zeros(mol.GetNumAtoms(), dtype=torch.bool)
        for match in matches:
            for atom_idx in match:
                member[atom_idx] = True
        anchors[group_id] = torch.nonzero(member, as_tuple=False).flatten()
    return anchors


class GraphFeaturizer:
    """Convert a SMILES string into tensor graph data."""

    def __init__(
        self,
        *,
        functional_groups: dict[str, str] | None = None,
        include_scaffold: bool = True,
    ):
        self.functional_groups = functional_groups or DEFAULT_FUNCTIONAL_GROUPS
        self.include_scaffold = include_scaffold

    def featurize_mol(
        self,
        mol: Chem.Mol,
        *,
        smiles: str | None = None,
        entity_id: str | None = None,
        include_3d: bool = False,
        seed: int = 42,
    ) -> GraphData:
        atom_type = []
        atom_feats = []
        for atom in mol.GetAtoms():
            atom_type.append(ATOM_TYPE_INDEX.get(atom.GetAtomicNum(), UNKNOWN_ATOM_TYPE))
            atom_feats.append(_atom_features(atom))

        src: list[int] = []
        dst: list[int] = []
        bond_types: list[int] = []
        bond_feats: list[list[float]] = []
        bond_indices: list[int] = []
        for bond_idx, bond in enumerate(mol.GetBonds()):
            a, b = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
            btype = _bond_type_index(bond)
            bfeat = _bond_features(bond)
            for x, y in ((a, b), (b, a)):
                src.append(x)
                dst.append(y)
                bond_types.append(btype)
                bond_feats.append(bfeat)
                bond_indices.append(bond_idx)

        smiles_text = smiles or Chem.MolToSmiles(mol)
        data = GraphData(
            atom_type=torch.tensor(atom_type, dtype=torch.long),
            atom_features=torch.tensor(atom_feats, dtype=torch.float32),
            edge_index=torch.tensor([src, dst], dtype=torch.long)
            if src
            else torch.zeros((2, 0), dtype=torch.long),
            bond_type=torch.tensor(bond_types, dtype=torch.long),
            bond_features=torch.tensor(bond_feats, dtype=torch.float32).reshape(-1, BOND_FEATURE_DIM),
            bond_index=torch.tensor(bond_indices, dtype=torch.long),
            smiles=smiles_text,
            entity_id=entity_id,
            scaffold_mask=_scaffold_atom_mask(mol) if self.include_scaffold else None,
            functional_groups=_functional_group_anchors(mol, self.functional_groups),
        )
        if include_3d:
            data.coords = compute_3d_coords(mol, seed=seed)
        return data

    def featurize_smiles(
        self,
        smiles: str,
        *,
        entity_id: str | None = None,
        include_3d: bool = False,
        seed: int = 42,
    ) -> GraphData:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            raise ValueError(f"invalid SMILES: {smiles!r}")
        return self.featurize_mol(
            mol,
            smiles=smiles,
            entity_id=entity_id,
            include_3d=include_3d,
            seed=seed,
        )

    def featurize_entities(
        self,
        entities: Iterable[Any],
        *,
        include_3d: bool = False,
        seed: int = 42,
    ) -> list[GraphData]:
        return [
            self.featurize_smiles(
                e.canonical_smiles,
                entity_id=e.entity_id,
                include_3d=include_3d,
                seed=seed + i,
            )
            for i, e in enumerate(entities)
        ]


def collate_graphs(graphs: Sequence[GraphData]) -> BatchGraphs:
    """Concatenate variable-size graphs with a graph-index batch vector."""

    atom_types, atom_feats, edge_indices, bond_types, bond_feats = [], [], [], [], []
    bond_indices, batches = [], []
    smiles = []
    node_offset = 0
    edge_offset = 0
    bond_offset = 0
    has_coords = all(g.coords is not None for g in graphs) and bool(graphs)
    coords_list, scaffold_masks = [], []
    group_anchors: list[tuple[int, torch.Tensor]] = []
    for gi, g in enumerate(graphs):
        n = len(g)
        atom_types.append(g.atom_type)
        atom_feats.append(g.atom_features)
        if g.edge_index.numel():
            edge_indices.append(g.edge_index + node_offset)
            bond_types.append(g.bond_type)
            bond_feats.append(g.bond_features)
            bond_indices.append(g.bond_index + bond_offset)
        else:
            edge_indices.append(torch.zeros((2, 0), dtype=torch.long))
            bond_types.append(torch.zeros(0, dtype=torch.long))
            bond_feats.append(torch.zeros((0, BOND_FEATURE_DIM), dtype=torch.float32))
            bond_indices.append(torch.zeros(0, dtype=torch.long))
        batches.append(torch.full((n,), gi, dtype=torch.long))
        smiles.append(g.smiles)
        if g.scaffold_mask is not None:
            scaffold_masks.append(g.scaffold_mask)
        if g.coords is not None:
            coords_list.append(g.coords)
        for group_id, local_nodes in g.functional_groups.items():
            group_anchors.append((gi, local_nodes + node_offset))
        node_offset += n
        if g.edge_index.numel():
            edge_offset += int(g.edge_index.shape[1])
        if g.bond_index.numel():
            bond_offset += int(g.bond_index.max().item()) + 1
    batch = BatchGraphs(
        atom_type=torch.cat(atom_types),
        atom_features=torch.cat(atom_feats),
        edge_index=torch.cat(edge_indices, dim=1),
        bond_type=torch.cat(bond_types),
        bond_features=torch.cat(bond_feats),
        bond_index=torch.cat(bond_indices),
        batch=torch.cat(batches),
        num_graphs=len(graphs),
        smiles=smiles,
        coords=torch.cat(coords_list) if has_coords else None,
        scaffold_mask=torch.cat(scaffold_masks) if scaffold_masks else None,
        group_anchors=group_anchors,
    )
    return batch


def mask_atoms(
    batch: BatchGraphs,
    node_mask: torch.Tensor,
) -> BatchGraphs:
    """Return a copy with masked atom types/features (labels read separately)."""

    out = BatchGraphs(**{**batch.__dict__, "group_anchors": list(batch.group_anchors)})
    out.atom_type = batch.atom_type.clone()
    out.atom_features = batch.atom_features.clone()
    out.atom_type[node_mask] = MASK_ATOM_TYPE
    out.atom_features[node_mask] = 0.0
    if out.coords is not None:
        out.coords = out.coords.clone()
        out.coords[node_mask] = 0.0
    return out


def mask_bonds(
    batch: BatchGraphs,
    bond_index_mask: torch.Tensor,
) -> BatchGraphs:
    """Mask whole undirected bonds (both directed edges) selected by bond index."""

    out = BatchGraphs(**{**batch.__dict__, "group_anchors": list(batch.group_anchors)})
    out.bond_type = batch.bond_type.clone()
    out.bond_features = batch.bond_features.clone()
    edge_mask = torch.isin(batch.bond_index, bond_index_mask)
    out.bond_type[edge_mask] = MASK_BOND_TYPE
    out.bond_features[edge_mask] = 0.0
    return out


@dataclass
class GraphEncoderConfig:
    hidden_dim: int = 64
    num_layers: int = 2
    dropout: float = 0.1
    use_smiles: bool = False
    smiles_dim: int = 256
    use_3d: bool = False

    def to_dict(self) -> dict[str, Any]:
        return self.__dict__.copy()


class _GINEBlock(nn.Module):
    def __init__(self, dim: int, dropout: float):
        super().__init__()
        self.edge_lin = nn.Linear(dim, dim)
        self.mlp = nn.Sequential(nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, dim))
        self.norm = nn.LayerNorm(dim)
        self.dropout = dropout

    def forward(
        self,
        h: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor,
    ) -> torch.Tensor:
        if edge_index.numel():
            src, dst = edge_index
            msg = F.relu(h[src] + self.edge_lin(edge_attr))
            agg = torch.zeros_like(h).index_add_(0, dst, msg)
        else:
            agg = torch.zeros_like(h)
        out = self.mlp(h + agg)
        out = F.dropout(out, p=self.dropout, training=self.training)
        return self.norm(h + out)


class MolecularGraphEncoder(nn.Module):
    """Message passing network with an explicit atom-level and graph-level API."""

    def __init__(self, config: GraphEncoderConfig | None = None):
        super().__init__()
        self.config = config or GraphEncoderConfig()
        dim = self.config.hidden_dim
        self.atom_embedding = nn.Embedding(NUM_ATOM_TYPES, dim)
        self.atom_feature_proj = nn.Linear(ATOM_FEATURE_DIM, dim)
        self.bond_embedding = nn.Embedding(NUM_BOND_TYPES, dim)
        self.bond_feature_proj = nn.Linear(BOND_FEATURE_DIM, dim)
        self.coord_proj = nn.Linear(3, dim) if self.config.use_3d else None
        self.smiles_proj = (
            nn.Linear(self.config.smiles_dim, dim)
            if self.config.use_smiles
            else None
        )
        self.layers = nn.ModuleList(
            [_GINEBlock(dim, self.config.dropout) for _ in range(self.config.num_layers)]
        )
        self.readout = nn.Sequential(
            nn.Linear(dim * 2, dim), nn.GELU(), nn.Linear(dim, dim)
        )
        self.output_norm = nn.LayerNorm(dim)
        self.atom_type_head = nn.Linear(dim, NUM_ATOM_TYPES)
        self.bond_type_head = nn.Linear(dim, NUM_BOND_TYPES)

    def forward(
        self,
        batch: BatchGraphs,
        smiles_features: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        h = self.atom_embedding(batch.atom_type) + self.atom_feature_proj(
            batch.atom_features
        )
        if self.coord_proj is not None:
            if batch.coords is None:
                raise ValueError("use_3d=True but batch.coords is None")
            h = h + self.coord_proj(batch.coords)
        edge_attr = self.bond_embedding(batch.bond_type) + self.bond_feature_proj(
            batch.bond_features
        )
        for layer in self.layers:
            h = layer(h, batch.edge_index, edge_attr)

        b = batch.num_graphs
        dim = self.config.hidden_dim
        sum_pool = torch.zeros(b, dim, device=h.device, dtype=h.dtype).index_add_(
            0, batch.batch, h
        )
        counts = torch.bincount(batch.batch, minlength=b).clamp_min(1)
        mean_pool = sum_pool / counts.to(h.dtype).unsqueeze(1)
        max_pool = torch.full((b, dim), float("-inf"), device=h.device, dtype=h.dtype)
        max_pool = max_pool.scatter_reduce(
            0, batch.batch.unsqueeze(1).expand(-1, dim), h, reduce="amax", include_self=False
        )
        g = self.readout(torch.cat([mean_pool, max_pool], dim=-1))
        if self.smiles_proj is not None:
            if smiles_features is None:
                raise ValueError("use_smiles=True but smiles_features is None")
            g = g + self.smiles_proj(smiles_features)
        g = F.normalize(self.output_norm(g), dim=-1)
        return {
            "atom_embeddings": h,
            "mol_embedding": g,
            "atom_logits": self.atom_type_head(h),
            "bond_logits": self.bond_type_head(
                self._bond_representations(h, batch)
            ),
        }

    @staticmethod
    def _bond_representations(h: torch.Tensor, batch: BatchGraphs) -> torch.Tensor:
        if batch.edge_index.numel() == 0:
            return torch.zeros((0, h.shape[1]), device=h.device, dtype=h.dtype)
        src, dst = batch.edge_index
        return 0.5 * (h[src] + h[dst])

    @torch.no_grad()
    def encode_smiles(
        self,
        smiles: str,
        *,
        include_3d: bool | None = None,
        seed: int = 42,
    ) -> dict[str, torch.Tensor]:
        from .text import smiles_character_features

        use_3d = self.config.use_3d if include_3d is None else include_3d
        g = GraphFeaturizer().featurize_smiles(
            smiles, include_3d=use_3d, seed=seed
        )
        batch = collate_graphs([g])
        sf = (
            torch.from_numpy(smiles_character_features(smiles, self.config.smiles_dim)).unsqueeze(0)
            if self.config.use_smiles
            else None
        )
        return self(batch, sf)


def num_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
