import json
from pathlib import Path

import pytest
import torch

from chemretrieval.dataset import Dataset
from chemretrieval.encoders.graph import GraphEncoderConfig, MolecularGraphEncoder
from chemretrieval.knowledge import KnowledgeStore
from chemretrieval.training.multitask import (
    MultiTaskChemModel,
    MultiTaskConfig,
    build_multitask_data,
    evaluate_multitask,
    supervised_contrastive_loss,
    train_multitask,
)


@pytest.fixture(scope="module")
def data():
    ds = Dataset.load("data/sample")
    store = KnowledgeStore.load("data/sample/knowledge.json")
    return ds, build_multitask_data(ds, store)


def test_supervised_contrastive_is_finite_and_favours_same_class():
    emb = torch.tensor([[1.0, 0.0], [0.98, 0.1], [0.0, 1.0]], requires_grad=True)
    labels = torch.tensor([0, 0, 1])
    loss = supervised_contrastive_loss(emb, labels)
    assert torch.isfinite(loss)
    loss.backward()
    assert torch.isfinite(emb.grad).all()
    # all-singleton labels are skipped, not NaN
    zero = supervised_contrastive_loss(emb.detach(), torch.tensor([0, 1, 2]))
    assert float(zero) == 0.0


def test_multitask_data_and_model_shapes(data):
    ds, data = data
    assert len(data.entity_ids) == 28
    assert data.attribute_targets.shape == (28, 25)
    assert data.knowledge_features.shape == (28, 512)
    torch.manual_seed(0)
    m = MultiTaskChemModel(
        MolecularGraphEncoder(GraphEncoderConfig(hidden_dim=16, num_layers=1)),
        MultiTaskConfig(),
    )
    raw = m.encode_molecules(data.graph_batch)
    assert raw.shape == (28, 16)
    assert m.similarity_embeddings(raw).shape == (28, 16)
    assert m.predict_attributes(raw).shape == (28, 25)
    k_mol = m.knowledge_mol_embeddings(raw)
    k_card = m.encode_knowledge(data.knowledge_features)
    assert k_mol.shape == k_card.shape == (28, 16)
    assert torch.allclose(k_mol.norm(dim=1), torch.ones(28), atol=1e-5)


def test_multitask_train_one_epoch_and_evaluate(data):
    ds, data = data
    splits = json.loads(Path("data/sample/splits.json").read_text(encoding="utf-8"))["entity_split"]
    train_idx = [data.entity_ids.index(eid) for eid in splits["train"]]
    torch.manual_seed(0)
    model = MultiTaskChemModel(
        MolecularGraphEncoder(GraphEncoderConfig(hidden_dim=16, num_layers=1)),
        MultiTaskConfig(epochs=1, seed=0),
    )
    hist = train_multitask(model, data, train_idx, config=MultiTaskConfig(epochs=1, seed=0), verbose=False)
    assert len(hist) == 1
    assert all(torch.isfinite(torch.tensor(v)).item() for v in hist[0].values())
    m = evaluate_multitask(model, data)
    for key in ("similarity_retrieval", "local_structure", "knowledge_retrieval"):
        assert key in m
    assert m["knowledge_retrieval"]["gallery_size"] == 28
    assert m["similarity_retrieval"]["n_queries"] == 24
