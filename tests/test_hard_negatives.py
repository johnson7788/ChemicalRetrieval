import json
from pathlib import Path

import numpy as np

from chemretrieval.dataset import Dataset
from chemretrieval.hard_negatives import (
    image_cosine,
    image_feature,
    mine_hard_negatives,
)
from chemretrieval.normalize import inchi_key, standardize_smiles
from chemretrieval.schema import MoleculeEntity


def _entity(entity_id: str, smiles: str) -> MoleculeEntity:
    canonical = standardize_smiles(smiles)
    return MoleculeEntity(
        entity_id=entity_id,
        canonical_smiles=canonical,
        inchi_key=inchi_key(canonical),
        name=entity_id,
    )


def test_stereoisomer_is_detected_as_hard_negative():
    l_lactic = _entity("l", "C[C@H](O)C(=O)O")
    d_lactic = _entity("d", "C[C@@H](O)C(=O)O")
    result = mine_hard_negatives(Dataset(entities=[l_lactic, d_lactic]))
    pairs = result["pairs"]
    assert pairs
    assert all(p["relationship"] == "stereoisomer" for p in pairs)
    assert all(p["same_connectivity"] for p in pairs)
    assert all(p["same_formula"] for p in pairs)
    assert all(p["negative_for"] == ["exact_match"] for p in pairs)


def test_constitutional_isomer_and_same_scaffold_are_distinguished():
    ethanol = _entity("ethanol", "CCO")
    dimethyl_ether = _entity("dme", "COC")
    ethylbenzene = _entity("eb", "CCc1ccccc1")
    propylbenzene = _entity("pb", "CCCc1ccccc1")
    result = mine_hard_negatives(
        Dataset(entities=[ethanol, dimethyl_ether, ethylbenzene, propylbenzene]),
        min_tanimoto=0.0,
    )
    rels = {
        (p["query_id"], p["candidate_id"]): p["relationship"]
        for p in result["pairs"]
    }
    assert rels[("ethanol", "dme")] == "constitutional_isomer"
    assert rels[("eb", "pb")] == "same_scaffold_different_substituent"
    for p in result["pairs"]:
        if p["same_scaffold"]:
            assert "similarity_scaffold" not in p["negative_for"]


def test_identical_structures_are_not_negatives():
    a = _entity("a", "CCO")
    b = _entity("b", "OCC")
    result = mine_hard_negatives(Dataset(entities=[a, b]))
    assert result["pairs"] == []


def test_mining_never_labels_same_scaffold_as_similarity_negative():
    ds = Dataset.load("data/sample")
    splits = json.loads(Path("data/sample/splits.json").read_text(encoding="utf-8"))
    train_ids = splits["entity_split"]["train"]
    result = mine_hard_negatives(
        ds, entity_ids=train_ids, data_dir="data/sample"
    )
    assert result["counts"]["pairs"] > 0
    assert result["counts"]["by_task"]["exact_match"] == result["counts"]["pairs"]
    assert result["counts"]["by_task"]["similarity_scaffold"] < result["counts"]["pairs"]
    for p in result["pairs"]:
        if p["same_scaffold"]:
            assert "similarity_scaffold" not in p["negative_for"]
        else:
            assert "similarity_scaffold" in p["negative_for"]
    assert any("image_confusable_proxy" in p["categories"] for p in result["pairs"])
    assert result["counts"]["by_relationship"].get("constitutional_isomer", 0) > 0
    assert all(len([p for p in result["pairs"] if p["query_id"] == qid]) <= 10 for qid in train_ids)


def test_image_proxy_is_normalized_and_self_similarity_is_one():
    ds = Dataset.load("data/sample")
    paths = [
        Path("data/sample") / m.value
        for m in ds.modalities
        if m.modality == "image"
    ]
    a = image_feature(paths[0])
    b = image_feature(paths[1])
    assert a.shape == (32 * 32,)
    assert np.isclose(image_cosine(a, a), 1.0)
    assert -1.0 <= image_cosine(a, b) <= 1.0


def test_max_per_query_limits_output():
    ds = Dataset.load("data/sample")
    result = mine_hard_negatives(ds, min_tanimoto=0.0, max_per_query=2)
    by_query: dict[str, int] = {}
    for p in result["pairs"]:
        by_query[p["query_id"]] = by_query.get(p["query_id"], 0) + 1
    assert max(by_query.values()) <= 2
