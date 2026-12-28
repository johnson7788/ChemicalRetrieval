import json
from pathlib import Path

import torch

from chemretrieval.dataset import Dataset
from chemretrieval.encoders.graph import GraphEncoderConfig, MolecularGraphEncoder
from chemretrieval.encoders.multimodal import MultimodalChemModel, MultimodalConfig
from chemretrieval.training.alignment import (
    AlignmentConfig,
    _gallery_direction,
    alignment_loss,
    build_alignment_data,
    evaluate_alignment,
    evaluate_alignment_gallery,
    load_alignment_checkpoint,
    save_alignment_checkpoint,
    train_alignment,
)
from chemretrieval.training.structure_constraints import (
    StructuralConstraintModule,
    fit_scaffold_vocab,
)


def _data():
    ds = Dataset.load("data/sample")
    splits = json.loads(Path("data/sample/splits.json").read_text(encoding="utf-8"))
    ids = splits["entity_split"]["train"][:4]
    return build_alignment_data(ds, "data/sample", ids)


def _model():
    torch.manual_seed(0)
    graph_encoder = MolecularGraphEncoder(
        GraphEncoderConfig(hidden_dim=16, num_layers=1)
    )
    cfg = MultimodalConfig(
        encoder_dim=16,
        text_hidden_dim=16,
        image_hidden_dim=16,
        adapter_dim=24,
        shared_hidden_dim=32,
    )
    return MultimodalChemModel(graph_encoder, cfg)


def test_alignment_bundle_has_all_modalities():
    data = _data()
    assert len(data.entity_ids) == 4
    assert data.images.shape == (4, 1, 64, 64)
    assert data.descriptions.shape == (4, 512)
    assert data.names.shape == (4, 512)
    assert data.attribute_targets.shape == (4, 25)
    assert data.smiles_features.shape == (4, 256)
    assert len(data.graphs) == 4


def test_multimodal_encoders_map_to_normalized_shared_space():
    data = _data()
    model = _model()
    z_s, graph_out = model.encode_structure_with_graph(
        data.graph_batch, data.smiles_features
    )
    z_i = model.encode_image(data.images)
    z_d = model.encode_text(data.descriptions)
    z_n = model.encode_text(data.names)
    for z in (z_s, z_i, z_d, z_n):
        assert z.shape == (4, 24)
        assert torch.allclose(z.norm(dim=1), torch.ones(4), atol=1e-5)
    assert graph_out["atom_embeddings"].shape[0] == data.graph_batch.atom_type.numel()
    assert model.shared_trunk is model.shared_trunk


def test_alignment_loss_infonce_and_matching_are_finite_and_backpropagate():
    data = _data()
    model = _model()
    cfg = AlignmentConfig(epochs=1, use_constraints=False, seed=1)
    loss, parts = alignment_loss(model, data, config=cfg)
    assert torch.isfinite(loss)
    for key in (
        "info_structure_image",
        "info_structure_description",
        "info_structure_name",
        "matching",
    ):
        assert key in parts
    loss.backward()
    assert any(p.grad is not None for p in model.image_encoder.parameters())
    assert any(p.grad is not None for p in model.text_encoder.parameters())
    assert any(p.grad is not None for p in model.structure_encoder.parameters())


def test_alignment_training_and_evaluation_smoke():
    data = _data()
    model = _model()
    cfg = AlignmentConfig(epochs=1, lr=1e-3, use_constraints=False, seed=2)
    history = train_alignment(data, model, config=cfg, verbose=False)
    assert len(history) == 1 and history[0]["epoch"] == 1
    assert history[0]["loss"] == history[0]["loss"]  # not NaN
    metrics = evaluate_alignment(model, data)
    assert set(metrics) >= {
        "structure->image",
        "image->structure",
        "structure->description",
        "description->structure",
        "structure->name",
        "name->structure",
    }
    assert all(v["n"] == 4 for v in metrics.values())
    assert all(0.0 <= v["top1"] <= 1.0 for v in metrics.values())


def test_gallery_direction_uses_other_modality_candidate_without_self_mask():
    q = torch.eye(2)
    g = torch.eye(2)
    result = _gallery_direction(q, g, ["a", "b"], ["a", "b"])
    assert result["recall@1"] == 1.0
    assert result["errors"] == []
    wrong = _gallery_direction(q, torch.eye(2).flip(0), ["a", "b"], ["a", "b"])
    assert wrong["recall@1"] == 0.0
    assert len(wrong["errors"]) == 2
    assert wrong["errors"][0]["predicted_entity_id"] == "b"


def test_gallery_evaluation_shape_and_recall_fields():
    data = _data()
    model = _model()
    result = evaluate_alignment_gallery(model, data, data)
    assert result["gallery_size"] == 4 and result["query_count"] == 4
    assert "structure->image" in result["directions"]
    d = result["directions"]["structure->image"]
    for key in ("recall@1", "recall@5", "recall@10", "mrr", "errors"):
        assert key in d


def test_constrained_training_adds_all_constraint_terms_and_gradients():
    data = _data()
    model = _model()
    vocab = fit_scaffold_vocab(data.graphs)
    module = StructuralConstraintModule(
        graph_dim=16, shared_dim=model.embedding_dim, n_scaffolds=len(vocab)
    )
    cfg = AlignmentConfig(epochs=1, lr=1e-3, use_constraints=True, seed=3)
    loss, parts = alignment_loss(
        model, data, config=cfg, constraint_module=module
    )
    assert torch.isfinite(loss)
    assert "constraints" in parts
    for key in (
        "constraint_atom",
        "constraint_bond",
        "constraint_functional_group",
        "constraint_scaffold",
        "constraint_attribute",
        "constraint_scaffold_class",
    ):
        assert key in parts
        assert parts[key] == parts[key]
    loss.backward()
    assert module.local_projector[0].weight.grad is not None


def test_alignment_checkpoint_roundtrip(tmp_path):
    data = _data()
    model = _model()
    vocab = fit_scaffold_vocab(data.graphs)
    cfg = AlignmentConfig(epochs=1, use_constraints=False)
    path = tmp_path / "alignment.pt"
    save_alignment_checkpoint(
        path, model, cfg, scaffold_vocab=vocab, extra={"variant": "test"}
    )
    loaded, payload = load_alignment_checkpoint(path)
    assert payload["extra"]["variant"] == "test"
    model.eval()
    with torch.no_grad():
        a = model.encode_image(data.images)
        b = loaded.encode_image(data.images)
    assert torch.allclose(a, b, atol=1e-5)
