import torch

from chemretrieval.dataset import Dataset
from chemretrieval.encoders.graph import (
    GraphEncoderConfig,
    GraphFeaturizer,
    MolecularGraphEncoder,
    collate_graphs,
)
from chemretrieval.training.structure_constraints import (
    NUM_STRUCTURAL_ATTRIBUTES,
    ConstraintWeights,
    StructuralConstraintModule,
    fit_scaffold_vocab,
    scaffold_targets,
    structural_attribute_targets,
)


def _graphs():
    return GraphFeaturizer().featurize_entities(Dataset.load("data/sample").entities[:4])


def test_attribute_targets_shape_range_and_chemistry():
    graphs = _graphs()
    targets = structural_attribute_targets(graphs)
    assert targets.shape == (4, NUM_STRUCTURAL_ATTRIBUTES)
    assert torch.all(targets >= 0) and torch.all(targets <= 1)
    # first graph is aspirin: C9H8O4, 13 heavy atoms -> carbon fraction 9/13
    assert abs(float(targets[0, 0]) - 9 / 13) < 1e-5
    assert abs(float(targets[0, 1]) - 0.0) < 1e-5  # no N
    assert float(targets[0, 2]) > 0  # oxygen fraction


def test_scaffold_vocab_targets_and_acylcic():
    graphs = _graphs()
    vocab = fit_scaffold_vocab(graphs)
    labels = scaffold_targets(graphs, vocab)
    assert all(0 <= int(v) < len(vocab) for v in labels)
    unknown = scaffold_targets(graphs, {})
    assert torch.all(unknown == -1)
    acyclic = GraphFeaturizer().featurize_smiles("CCO")
    assert acyclic.scaffold_mask is not None and int(acyclic.scaffold_mask.sum()) == 0


def test_constraint_module_terms_and_gradients():
    graphs = _graphs()
    batch = collate_graphs(graphs)
    encoder = MolecularGraphEncoder(GraphEncoderConfig(hidden_dim=16, num_layers=1))
    out = encoder(batch)
    torch.manual_seed(0)
    vocab = fit_scaffold_vocab(graphs)
    module = StructuralConstraintModule(
        graph_dim=16, shared_dim=24, n_scaffolds=len(vocab)
    )
    img = torch.randn(4, 24)
    img = img / img.norm(dim=1, keepdim=True)
    txt = torch.randn(4, 24)
    txt = txt / txt.norm(dim=1, keepdim=True)
    targets = structural_attribute_targets(graphs)
    labels = scaffold_targets(graphs, vocab)
    result = module(
        out,
        batch,
        img,
        txt,
        attribute_targets=targets,
        scaffold_labels=labels,
        weights=ConstraintWeights(),
    )
    assert torch.isfinite(result["loss"])
    for key in (
        "atom",
        "bond",
        "functional_group",
        "scaffold",
        "attribute",
        "scaffold_class",
    ):
        assert key in result and torch.isfinite(result[key])
    result["loss"].backward()
    assert module.local_projector[0].weight.grad is not None
    assert module.attribute_head[1].weight.grad is not None
