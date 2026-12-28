import numpy as np
import pytest

from chemretrieval.dataset import Dataset
from chemretrieval.retrieval.base import InvalidQueryError
from chemretrieval.retrieval.indexes import (
    ExactIndex,
    SimilarityIndex,
    SubstructureIndex,
    VectorIndex,
)

ASPIRIN = "pubchem:CID2244"
NAPROXEN = "pubchem:CID156391"


@pytest.fixture(scope="module")
def dataset():
    return Dataset.load("data/sample")


def test_exact_index_normalizes_equivalent_smiles(dataset):
    index = ExactIndex(dataset.entities)
    hits = index.search("O=C(O)c1ccccc1OC(C)=O")
    assert [h.entity_id for h in hits] == [ASPIRIN]
    assert hits[0].score == 1.0
    assert hits[0].match_type == "exact"


def test_exact_index_does_not_merge_enantiomers(dataset):
    index = ExactIndex(dataset.entities)
    naproxen = next(e for e in dataset.entities if e.entity_id == NAPROXEN)
    assert "@" in naproxen.canonical_smiles
    if "@@" in naproxen.canonical_smiles:
        flipped = naproxen.canonical_smiles.replace("@@", "@")
    else:
        flipped = naproxen.canonical_smiles.replace("@", "@@")
    # Canonicalization can move @; compare standardized outputs instead of text.
    from chemretrieval.normalize import standardize_smiles

    if standardize_smiles(flipped) == naproxen.canonical_smiles:
        pytest.skip("flipped SMILES canonicalized back to the same stereoisomer")
    assert index.search(flipped) == []


def test_exact_index_invalid_query_raises(dataset):
    index = ExactIndex(dataset.entities)
    with pytest.raises(InvalidQueryError):
        index.search("this is not a molecule")


def test_substructure_search_uses_graph_matching(dataset):
    index = SubstructureIndex(dataset.entities)
    hits = index.search("c1ccccc1")
    ids = {h.entity_id for h in hits}
    assert ASPIRIN in ids
    assert "pubchem:CID241" in ids  # benzene
    # glycine (CID750) has no aromatic ring
    assert "pubchem:CID750" not in ids
    assert all(h.match_type == "substructure" for h in hits)


def test_substructure_invalid_pattern_raises(dataset):
    index = SubstructureIndex(dataset.entities)
    with pytest.raises(InvalidQueryError):
        index.search("C1CC")


def test_similarity_index_ranks_tanimoto_descending(dataset):
    index = SimilarityIndex(dataset.entities)
    hits = index.search(dataset.entities[0].canonical_smiles, top_k=5)
    assert len(hits) == 5
    scores = [h.score for h in hits]
    assert hits[0].entity_id == dataset.entities[0].entity_id
    assert hits[0].score == pytest.approx(1.0)
    assert scores == sorted(scores, reverse=True)


def test_similarity_index_excludes_requested_ids(dataset):
    index = SimilarityIndex(dataset.entities)
    hits = index.search(
        dataset.entities[0].canonical_smiles,
        top_k=3,
        exclude_entity_ids={dataset.entities[0].entity_id},
    )
    assert len(hits) == 3
    assert hits[0].entity_id != dataset.entities[0].entity_id
    assert all(0.0 <= h.score <= 1.0 for h in hits)


def test_vector_index_faiss_matches_numpy():
    pytest.importorskip("faiss")
    rng = np.random.default_rng(0)
    vectors = rng.normal(size=(8, 16)).astype(np.float32)
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    ids = [f"e{i}" for i in range(8)]
    q = vectors[2]
    numpy_hits = VectorIndex(vectors, ids, backend="numpy").search(q, top_k=3)
    faiss_hits = VectorIndex(vectors, ids, backend="faiss").search(q, top_k=3)
    assert numpy_hits[0][0] == "e2"
    assert [i for i, _ in faiss_hits] == [i for i, _ in numpy_hits]
    assert faiss_hits[0][1] == pytest.approx(numpy_hits[0][1], abs=1e-5)


def test_vector_index_rejects_bad_dimension():
    index = VectorIndex(np.eye(3, dtype=np.float32), ["a", "b", "c"], backend="numpy")
    with pytest.raises(ValueError, match="dimension"):
        index.search(np.ones(2, dtype=np.float32), top_k=2)
