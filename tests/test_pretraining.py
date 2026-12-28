import json

import torch

from chemretrieval.dataset import Dataset
from chemretrieval.encoders.graph import (
    GraphEncoderConfig,
    GraphFeaturizer,
    collate_graphs,
)
from chemretrieval.training.pretrain import (
    MaskedPretrainConfig,
    embed_graphs,
    load_graph_checkpoint,
    pretrain_graph_encoder,
    seed_everything,
    train_step,
)

def _graphs():
    return GraphFeaturizer().featurize_entities(Dataset.load("data/sample").entities[:4])


def test_train_step_returns_masked_reconstruction_and_contrastive_terms():
    graphs = _graphs()
    batch = collate_graphs(graphs)
    seed_everything(0)
    from chemretrieval.encoders.graph import MolecularGraphEncoder

    model = MolecularGraphEncoder(GraphEncoderConfig(hidden_dim=16, num_layers=1))
    gen = torch.Generator().manual_seed(0)
    loss, metrics = train_step(
        model, batch, config=MaskedPretrainConfig(), graphs=graphs, generator=gen
    )
    assert torch.isfinite(loss) and loss.requires_grad
    assert metrics["masked_atoms"] > 0 and metrics["masked_bonds"] > 0
    assert metrics["atom_masked_accuracy"] >= 0.0
    assert 0.0 <= metrics["bond_masked_accuracy"] <= 1.0
    assert "contrastive_loss" in metrics
    loss.backward()
    assert any(p.grad is not None for p in model.parameters())


def test_pretrain_saves_checkpoint_and_config_and_loads(tmp_path):
    graphs = _graphs()
    model_config = GraphEncoderConfig(hidden_dim=16, num_layers=1)
    cfg = MaskedPretrainConfig(
        epochs=2, batch_size=4, lr=1e-3, atom_mask_rate=0.2, bond_mask_rate=0.2
    )
    ckpt = tmp_path / "graph.pt"
    hist_path = tmp_path / "history.json"
    model, history = pretrain_graph_encoder(
        graphs,
        config=cfg,
        model_config=model_config,
        checkpoint_path=ckpt,
        history_path=hist_path,
        verbose=False,
    )
    assert len(history) == 2
    assert all("atom_loss" in r and "bond_loss" in r for r in history)
    assert ckpt.exists() and hist_path.exists()
    saved = torch.load(ckpt, map_location="cpu", weights_only=False)
    assert saved["model_config"]["hidden_dim"] == 16
    assert saved["pretrain_config"]["epochs"] == 2
    assert json.loads(hist_path.read_text())["history"][0]["epoch"] == 1
    loaded = load_graph_checkpoint(ckpt)
    with torch.no_grad():
        a = embed_graphs(model, graphs)
        b = embed_graphs(loaded, graphs)
    assert torch.allclose(a, b, atol=1e-5)
    assert a.shape == (4, 16)
    assert torch.allclose(a.norm(dim=1), torch.ones(4), atol=1e-5)


def test_pretrain_accepts_smiles_features(tmp_path):
    graphs = GraphFeaturizer().featurize_entities(
        Dataset.load("data/sample").entities[:3]
    )
    cfg = MaskedPretrainConfig(epochs=1, batch_size=3)
    model_cfg = GraphEncoderConfig(
        hidden_dim=16, num_layers=1, use_smiles=True, smiles_dim=16
    )
    model, history = pretrain_graph_encoder(
        graphs,
        config=cfg,
        model_config=model_cfg,
        checkpoint_path=tmp_path / "g.pt",
        verbose=False,
    )
    assert history[0]["loss"] == history[0]["loss"]
