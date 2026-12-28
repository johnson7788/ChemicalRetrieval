import json

import pytest

from chemretrieval.dataset import Dataset
from chemretrieval.retrieval import ChemRetrievalEngine

ASPIRIN = "pubchem:CID2244"
ASPIRIN_SMILES = "CC(=O)Oc1ccccc1C(=O)O"


@pytest.fixture(scope="module")
def engine():
    return ChemRetrievalEngine(Dataset.load("data/sample"))


def test_exact_search_returns_unified_hit(engine):
    response = engine.search_exact(ASPIRIN_SMILES, top_k=5)
    assert response.ok
    assert response.mode == "exact"
    assert response.query_standardized == ASPIRIN_SMILES
    hit = response.results[0]
    assert hit.entity_id == ASPIRIN
    assert hit.match_type == "exact"
    assert hit.score == 1.0
    assert hit.entity["inchi_key"] == "BSYNRYMUTXBXSQ-UHFFFAOYSA-N"
    assert "PubChem" in hit.sources
    assert isinstance(hit.vector, list) and len(hit.vector) == 2048
    assert response.to_dict() == json.loads(json.dumps(response.to_dict()))


def test_similarity_search_sorted_and_top_k(engine):
    response = engine.search_similar(ASPIRIN_SMILES, top_k=4, include_vectors=False)
    assert response.ok
    assert len(response.results) == 4
    scores = [h.score for h in response.results]
    assert scores == sorted(scores, reverse=True)
    assert response.results[0].entity_id == ASPIRIN
    assert response.results[0].match_type == "similarity"
    assert response.results[0].vector is None


def test_substructure_search_returns_matches(engine):
    response = engine.search_substructure("c1ccccc1")
    assert response.ok
    ids = {hit.entity_id for hit in response.results}
    assert ASPIRIN in ids
    assert all(hit.match_type == "substructure" for hit in response.results)
    assert all(hit.score == 1.0 for hit in response.results)


@pytest.mark.parametrize("mode", ["exact", "similarity"])
def test_invalid_smiles_is_reported_not_silent(engine, mode):
    response = engine.search("not a molecule", mode=mode)
    assert not response.ok
    assert response.results == []
    assert response.errors[0]["code"] == "INVALID_SMILES"


def test_invalid_smarts_is_reported(engine):
    response = engine.search("C1CC", mode="substructure")
    assert not response.ok
    assert response.errors[0]["code"] == "INVALID_SMARTS"


def test_invalid_mode_and_top_k(engine):
    assert engine.search("CCO", mode="nonsense").errors[0]["code"] == "INVALID_MODE"
    assert engine.search("CCO", mode="exact", top_k=0).errors[0]["code"] == "INVALID_TOP_K"
    assert engine.search("CCO", mode="exact", top_k=-1).errors[0]["code"] == "INVALID_TOP_K"


def test_exclude_entity_ids_applies_to_all_modes(engine):
    for mode, query in [
        ("exact", ASPIRIN_SMILES),
        ("similarity", ASPIRIN_SMILES),
        ("substructure", "c1ccccc1"),
    ]:
        resp = engine.search(query, mode=mode, exclude_entity_ids=[ASPIRIN], top_k=3)
        assert ASPIRIN not in {h.entity_id for h in resp.results}


def test_describe_entity_and_unknown_entity(engine):
    described = engine.describe_entity(ASPIRIN)
    assert described["entity"]["entity_id"] == ASPIRIN
    assert {m["modality"] for m in described["modalities"]} >= {
        "structure",
        "name",
        "image",
        "description",
    }
    assert engine.describe_entity("missing")["error"]["code"] == "ENTITY_NOT_FOUND"


def test_search_with_chirality_option_does_not_crash(engine):
    response = engine.search_substructure(
        "[C@H](N)C(=O)O", use_chirality=True, query_kind="smiles"
    )
    assert response.ok
    assert all(hit.match_type == "substructure" for hit in response.results)
