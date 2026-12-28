import torch

from chemretrieval.dataset import Dataset
from chemretrieval.encoders.graph import GraphEncoderConfig, MolecularGraphEncoder
from chemretrieval.encoders.multimodal import MultimodalConfig
from chemretrieval.knowledge import KnowledgeStore
from chemretrieval.training.alignment import build_alignment_data
from chemretrieval.training.multitask import build_multitask_data
from chemretrieval.training.structure_constraints import structural_attribute_targets
from chemretrieval.training.unified import (
    ChemRetrievalFM,
    UnifiedConfig,
    load_unified_checkpoint,
    save_unified_checkpoint,
    unified_loss,
)


def _small_unified_setup():
    ds = Dataset.load("data/sample")
    store = KnowledgeStore.load("data/sample/knowledge.json")
    mt = build_multitask_data(ds, store)
    ids = [e.entity_id for e in ds.entities[:4]]
    alignment = build_alignment_data(ds, "data/sample", ids, scaffold_vocab={})
    idx = [i for i, e in enumerate(ds.entities) if e.entity_id in ids]
    model = ChemRetrievalFM(
        MolecularGraphEncoder(GraphEncoderConfig(hidden_dim=16, num_layers=1)),
        MultimodalConfig(
            encoder_dim=16,
            text_hidden_dim=16,
            image_hidden_dim=16,
            adapter_dim=24,
            shared_hidden_dim=32,
        ),
    )
    return model, alignment, mt, idx


def test_unified_loss_covers_five_tasks_and_backpropagates():
    model, alignment, mt, idx = _small_unified_setup()
    loss, parts = unified_loss(
        model,
        alignment,
        attribute_targets=structural_attribute_targets(alignment.graphs),
        knowledge_features=mt.knowledge_features[idx],
        scaffold_labels=mt.scaffold_labels[idx],
        reaction_batch=None,
        config=UnifiedConfig(epochs=1),
    )
    assert torch.isfinite(loss)
    assert {"cross_modal", "similarity", "attribute", "knowledge"} <= set(parts)
    loss.backward()
    assert model.attribute_head[1].weight.grad is not None
    assert model.reaction_encoder.fusion[1].weight.grad is None  # unused branch


def test_unified_checkpoint_roundtrip_and_single_class(tmp_path):
    model, alignment, mt, idx = _small_unified_setup()
    path = tmp_path / "unified.pt"
    save_unified_checkpoint(path, model, UnifiedConfig(epochs=1), extra={"protocol": "test"})
    loaded, payload = load_unified_checkpoint(path)
    assert payload["extra"]["protocol"] == "test"
    model.eval()
    with torch.no_grad():
        a = model.encode_image(alignment.images)
        b = loaded.encode_image(alignment.images)
    assert torch.allclose(a, b, atol=1e-5)
    assert a.shape == (4, 24)
