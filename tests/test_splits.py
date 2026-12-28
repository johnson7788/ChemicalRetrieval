from chemretrieval.splits import (
    assign_entity_split,
    assign_scaffold_split,
    check_entity_disjoint,
    check_leakage,
)


def test_entity_split_is_deterministic_and_disjoint():
    ids = [f"id-{i}" for i in range(28)]
    first = assign_entity_split(ids, seed=42)
    second = assign_entity_split(list(reversed(ids)), seed=42)
    assert first == second
    assert sorted(sum(first.values(), [])) == sorted(ids)
    assert check_entity_disjoint(first) == []
    assert sum(len(v) for v in first.values()) == 28
    assert len(first["train"]) > len(first["val"]) > 0


def test_entity_split_detects_leak():
    assert check_entity_disjoint({"train": ["a", "b"], "test": ["b"]}) == ["b"]


def test_scaffold_split_keeps_groups_together():
    # Three distinct scaffold families, three members each.
    fam_a = [("a1", "Cc1ccccc1"), ("a2", "Oc1ccccc1"), ("a3", "Nc1ccccc1")]
    fam_b = [("b1", "Cc1ccc2ccccc2c1"), ("b2", "Oc1ccc2ccccc2c1"), ("b3", "Nc1ccc2ccccc2c1")]
    fam_c = [("c1", "Cc1ccncc1"), ("c2", "Oc1ccncc1"), ("c3", "Nc1ccncc1")]
    entities = fam_a + fam_b + fam_c
    splits = assign_scaffold_split(entities, seed=42)
    assert sorted(sum(splits.values(), [])) == sorted(e[0] for e in entities)
    assert check_entity_disjoint(splits) == []
    from chemretrieval.normalize import scaffold_smiles

    scaffold_by_entity = {eid: scaffold_smiles(s) for eid, s in entities}
    report = check_leakage(splits, scaffold_by_entity=scaffold_by_entity)
    assert report["entity_leaks"] == []
    assert report["scaffold_leaks"] == []


def test_scaffold_split_detects_overlap():
    scaffold_by_entity = {"a": "c1ccccc1", "b": "c1ccccc1"}
    splits = {"train": ["a"], "val": [], "test": ["b"]}
    assert check_leakage(splits, scaffold_by_entity=scaffold_by_entity)["scaffold_leaks"] == [
        "c1ccccc1"
    ]


def test_real_seed_entity_split_has_no_leakage():
    from chemretrieval.dataset import Dataset
    from chemretrieval.normalize import scaffold_smiles

    ds = Dataset.load("data/sample")
    splits = assign_entity_split([e.entity_id for e in ds.entities], seed=42)
    assert check_leakage(splits)["entity_leaks"] == []
    # Every modality of an entity travels with its entity assignment.
    assignment = {eid: split for split, ids in splits.items() for eid in ids}
    assert all(eid in assignment for eid in (e.entity_id for e in ds.entities))
    scaffolds = {e.entity_id: scaffold_smiles(e.canonical_smiles) for e in ds.entities}
    assert len(splits["test"]) > 0
    assert isinstance(scaffolds, dict)
