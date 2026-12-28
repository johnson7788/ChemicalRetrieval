from pathlib import Path

from chemretrieval.reaction_data import condition_text, load_reaction_seed

ROOT = Path("data/reactions/ord_seed")


def test_reaction_seed_counts_and_product_disjoint_splits():
    ds = load_reaction_seed(ROOT, featurize=False)
    assert len(ds.reactions) == 750
    assert len(ds.product_gallery()) == 454
    assert {k: len(v) for k, v in ds.splits.items()} == {
        "train": 613,
        "val": 59,
        "test": 78,
    }
    sets = [set(v) for v in ds.product_splits.values()]
    assert not (sets[0] & sets[1]) and not (sets[0] & sets[2]) and not (sets[1] & sets[2])
    assert all(len(r.reactants) == 2 for r in ds.reactions)
    assert all(r.products[0] for r in ds.reactions)


def test_condition_text_has_temperature_solvent_catalyst_and_reagent():
    ds = load_reaction_seed(ROOT, featurize=False)
    text = condition_text(ds.reactions[0])
    assert "temperature" in text and "solvents" in text
    assert "catalysts" in text and "reagents" in text
    assert "celsius" in text


def test_reaction_seed_featurizes_graphs_and_condition_features():
    ds = load_reaction_seed(ROOT)
    assert len(ds.graphs) == len(ds.molecules)
    assert len(ds.graphs) >= 974
    assert ds.condition_features.shape == (750, 512)
    assert bool((ds.condition_features.norm(dim=1) > 0).all())
    assert ds.graph_index[ds.reactions[0].products[0]] >= 0
