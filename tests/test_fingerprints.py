import numpy as np
import pytest

from chemretrieval.fingerprints import (
    MorganConfig,
    MorganEncoder,
    tanimoto_matrix,
    tanimoto_similarity,
)


def test_fingerprint_shape_dtype_and_identity():
    enc = MorganEncoder(MorganConfig(radius=2, n_bits=2048))
    a = enc.encode_smiles("CCO")
    b = enc.encode_smiles("COC")
    assert a.shape == (2048,)
    assert a.dtype == np.float32
    assert set(np.unique(a)) <= {0.0, 1.0}
    assert tanimoto_similarity(a, a) == pytest.approx(1.0)
    assert tanimoto_similarity(a, b) == pytest.approx(tanimoto_similarity(b, a))
    assert 0.0 <= tanimoto_similarity(a, b) < 1.0


def test_tanimoto_matrix_matches_scalar_similarity():
    enc = MorganEncoder()
    entities = ["CCO", "CC(=O)O", "c1ccccc1", "CCN"]
    matrix = np.stack([enc.encode_smiles(s) for s in entities])
    q = enc.encode_smiles("CCO")
    scores = tanimoto_matrix(q, matrix)
    assert scores.shape == (4,)
    for i, value in enumerate(scores):
        assert value == pytest.approx(tanimoto_similarity(q, matrix[i]))


def test_fingerprint_rejects_bad_shape_for_tanimoto():
    with pytest.raises(ValueError, match="shapes differ"):
        tanimoto_similarity(np.zeros(4), np.zeros(5))
