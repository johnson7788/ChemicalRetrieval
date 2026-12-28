import math

import torch

from chemretrieval.encoders.graph import (
    GraphEncoderConfig,
    MolecularGraphEncoder,
    collate_graphs,
)
from chemretrieval.encoders.reaction import (
    ReactionContextEncoder,
    ReactionEncoderConfig,
    ReactionMatchingModel,
)
from chemretrieval.reaction_data import load_reaction_seed
from chemretrieval.training.reaction_matching import (
    ReactionMatchingConfig,
    load_reaction_checkpoint,
    product_to_reaction_metrics,
    reaction_metrics,
    train_reaction_matching,
)


def test_reaction_context_encoder_outputs_normalized_vectors_and_backprops():
    torch.manual_seed(0)
    enc = ReactionContextEncoder(
        ReactionEncoderConfig(graph_hidden_dim=16, output_dim=16, condition_dim=512)
    )
    reactant_emb = torch.randn(4, 16)
    reactant_batch = torch.tensor([0, 0, 1, 1])
    cond = torch.randn(2, 512)
    out = enc(reactant_emb, reactant_batch, cond)
    assert out.shape == (2, 16)
    assert torch.allclose(out.norm(dim=1), torch.ones(2), atol=1e-5)
    out.sum().backward()
    assert enc.fusion[1].weight.grad is not None


def test_reaction_matching_model_smoke_train_metrics_and_checkpoint(tmp_path):
    ds = load_reaction_seed()
    gcfg = GraphEncoderConfig(hidden_dim=16, num_layers=1)
    model = ReactionMatchingModel(
        MolecularGraphEncoder(gcfg),
        ReactionEncoderConfig(graph_hidden_dim=16, output_dim=16, condition_dim=512),
    )
    cfg = ReactionMatchingConfig(epochs=1, seed=0, train_graph_encoder=True)
    ckpt = tmp_path / "reaction.pt"
    history = train_reaction_matching(
        ds, model, config=cfg, checkpoint_path=ckpt, verbose=False
    )
    assert len(history) == 1
    assert math.isfinite(history[0]["loss"])
    assert ckpt.exists()
    metrics = reaction_metrics(model, ds, "test")
    assert metrics["n_reactions"] == 78
    assert metrics["gallery_size"] == 454
    assert 0.0 <= metrics["recall@1"] <= 1.0
    assert set(metrics) >= {"recall@5", "recall@10", "mrr", "top1_errors"}
    reverse = product_to_reaction_metrics(model, ds, "test")
    assert reverse["n_products"] == 45
    assert reverse["gallery_contexts"] == 750
    loaded = load_reaction_checkpoint(ckpt)
    with torch.no_grad():
        a = model.encode_products(model.encode_molecules(collate_graphs(ds.graphs[:2])))
        b = loaded.encode_products(loaded.encode_molecules(collate_graphs(ds.graphs[:2])))
    model.eval()
    with torch.no_grad():
        a = model.encode_products(model.encode_molecules(collate_graphs(ds.graphs[:2])))
    assert torch.allclose(a, b, atol=1e-5)
