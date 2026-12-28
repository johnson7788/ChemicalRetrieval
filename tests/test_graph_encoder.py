import numpy as np
import torch

from chemretrieval.dataset import Dataset
from chemretrieval.encoders.graph import (
    ATOM_FEATURE_DIM,
    BOND_FEATURE_DIM,
    MASK_ATOM_TYPE,
    MASK_BOND_TYPE,
    BatchGraphs,
    GraphEncoderConfig,
    GraphFeaturizer,
    MolecularGraphEncoder,
    collate_graphs,
    mask_atoms,
    mask_bonds,
)
from chemretrieval.encoders.text import smiles_character_features


def _entities():
    return Dataset.load("data/sample").entities


def test_graph_featurizer_shapes_and_scaffold():
    ent = next(e for e in _entities() if e.entity_id == "pubchem:CID2244")
    g = GraphFeaturizer().featurize_smiles(ent.canonical_smiles, entity_id=ent.entity_id)
    assert g.atom_features.shape[1] == ATOM_FEATURE_DIM
    assert g.bond_features.shape[1] == BOND_FEATURE_DIM
    assert g.edge_index.shape[0] == 2
    assert g.edge_index.shape[1] % 2 == 0
    # Every directed edge has a reverse edge.
    pairs = {tuple(g.edge_index[:, i].tolist()) for i in range(g.edge_index.shape[1])}
    assert all((b, a) in pairs for a, b in pairs)
    assert int(g.scaffold_mask.sum()) == 6  # benzene ring
    assert g.functional_groups  # aspirin has hydroxyl/carboxyl/ester/ring etc.
    assert g.entity_id == ent.entity_id


def test_collate_and_masking_do_not_mutate_source():
    graphs = GraphFeaturizer().featurize_entities(_entities()[:4])
    batch = collate_graphs(graphs)
    assert batch.num_graphs == 4
    assert int(batch.batch.max()) == 3
    assert batch.atom_type.shape[0] == sum(g.atom_type.shape[0] for g in graphs)
    assert batch.edge_index.shape[1] == sum(g.edge_index.shape[1] for g in graphs)
    assert len(torch.unique(batch.bond_index)) == sum(
        len(torch.unique(g.bond_index)) for g in graphs
    )

    node_mask = torch.zeros(batch.atom_type.shape[0], dtype=torch.bool)
    node_mask[0] = True
    original_type = batch.atom_type.clone()
    masked_atoms = mask_atoms(batch, node_mask)
    assert int(masked_atoms.atom_type[0]) == MASK_ATOM_TYPE
    assert torch.all(masked_atoms.atom_features[0] == 0)
    assert torch.equal(batch.atom_type, original_type)

    one_bond = torch.unique(batch.bond_index)[:1]
    masked_bonds = mask_bonds(batch, one_bond)
    edge_sel = torch.isin(batch.bond_index, one_bond)
    assert torch.all(masked_bonds.bond_type[edge_sel] == MASK_BOND_TYPE)
    assert torch.all(masked_bonds.bond_features[edge_sel] == 0)
    assert not torch.all(masked_bonds.bond_type == MASK_BOND_TYPE)


def test_graph_encoder_returns_atom_and_graph_embeddings():
    graphs = GraphFeaturizer().featurize_entities(_entities()[:5])
    batch = collate_graphs(graphs)
    torch.manual_seed(0)
    model = MolecularGraphEncoder(GraphEncoderConfig(hidden_dim=16, num_layers=2))
    out = model(batch)
    assert out["atom_embeddings"].shape == (batch.atom_type.numel(), 16)
    assert out["mol_embedding"].shape == (5, 16)
    assert torch.allclose(out["mol_embedding"].norm(dim=1), torch.ones(5), atol=1e-5)
    assert out["atom_logits"].shape[0] == batch.atom_type.numel()
    assert out["bond_logits"].shape[1] > 0
    loss = out["mol_embedding"].sum() + out["atom_logits"].mean()
    loss.backward()
    assert any(p.grad is not None for p in model.parameters())


def test_smiles_and_3d_feature_branches():
    graphs = GraphFeaturizer().featurize_entities(_entities()[:3], include_3d=True, seed=42)
    assert all(g.coords is not None for g in graphs)
    batch = collate_graphs(graphs)
    sf = torch.from_numpy(
        np.stack([smiles_character_features(g.smiles, 16) for g in graphs]).astype(np.float32)
    )
    cfg = GraphEncoderConfig(
        hidden_dim=16, num_layers=1, use_smiles=True, smiles_dim=16, use_3d=True
    )
    model = MolecularGraphEncoder(cfg)
    model.eval()
    out = model(batch, sf)
    assert out["atom_embeddings"].shape[0] == batch.atom_type.numel()
    assert out["mol_embedding"].shape == (3, 16)
    with torch.no_grad():
        one = model.encode_smiles(graphs[0].smiles, include_3d=True)
    assert one["mol_embedding"].shape == (1, 16)


def test_missing_optional_inputs_raise_clear_errors():
    g = GraphFeaturizer().featurize_smiles(_entities()[0].canonical_smiles)
    batch = collate_graphs([g])
    no3d = MolecularGraphEncoder(GraphEncoderConfig(hidden_dim=8, use_3d=True, num_layers=1))
    try:
        no3d(batch)
    except ValueError as exc:
        assert "coords" in str(exc)
    else:
        raise AssertionError("expected missing coords error")
    with_smiles = MolecularGraphEncoder(
        GraphEncoderConfig(hidden_dim=8, use_smiles=True, smiles_dim=16, num_layers=1)
    )
    try:
        with_smiles(batch)
    except ValueError as exc:
        assert "smiles_features" in str(exc)
    else:
        raise AssertionError("expected missing smiles_features error")


def test_3d_coordinates_are_deterministic_for_a_seed():
    e = _entities()[0]
    a = GraphFeaturizer().featurize_smiles(e.canonical_smiles, include_3d=True, seed=7)
    b = GraphFeaturizer().featurize_smiles(e.canonical_smiles, include_3d=True, seed=7)
    assert a.coords is not None and b.coords is not None
    assert torch.allclose(a.coords, b.coords)
