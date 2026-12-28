import numpy as np
import pytest
from rdkit import Chem

from backend import molecules as m

ASPIRIN = 'O=C(O)c1ccccc1OC(C)=O'


def test_preview_exact_and_row_lookup():
    p = m.preview(ASPIRIN)
    assert p['formula'] == 'C9H8O4' and 180 < p['weight'] < 181
    assert p['svg'].startswith('<svg')
    hit, = m.search(ASPIRIN, 'exact', 'rdkit', 5, False)
    assert hit['id'] == 'pubchem:CID2244' and hit['smiles'] == p['smiles']
    assert hit['source'] == 'PubChem' and hit['score'] is None
    assert m.lookup(0)['id'] == 'pubchem:CID1'
    with pytest.raises(IndexError):
        m.lookup(-1)


def test_smarts_and_highlight():
    query = '[#6]=[#8]'
    assert m.preview(query, 'substructure')['svg'].startswith('<svg')
    hits = m.search(query, 'substructure', 'rdkit', 3, False)
    assert len(hits) == 3
    for hit in hits:
        assert Chem.MolFromSmiles(hit['smiles']).HasSubstructMatch(Chem.MolFromSmarts(query))
        assert '<ellipse' in hit['svg'] and hit['match'] == '子结构匹配'


@pytest.mark.parametrize('model', ['morgan', 'gine'])
def test_similarity_order_and_exclusion(model):
    if model == 'gine' and not m.available():
        pytest.skip('GINE weights or runtime not installed')
    hits = m.search(ASPIRIN, 'similarity', model, 4, False)
    assert hits[0]['id'] == 'pubchem:CID2244' and hits[0]['score'] == pytest.approx(1, abs=1e-5)
    assert all(a['score'] >= b['score'] for a, b in zip(hits, hits[1:]))
    assert m.search(ASPIRIN, 'similarity', model, 3, True) == hits[1:]


def test_no_cache_gine(monkeypatch, tmp_path):
    if not m.available():
        pytest.skip('GINE weights or runtime not installed')
    rows = m._records()[0][:5]
    monkeypatch.setattr(m, '_records', lambda: (rows, {}))
    monkeypatch.setattr(m, 'CACHE', tmp_path / 'absent.npy')
    vectors = m._vectors.__wrapped__()
    assert vectors.shape == (5, 64)
    np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-6)


def test_invalid_queries_and_no_silent_fallback(monkeypatch, tmp_path):
    for text in ('', '   ', 'CC invalid', 'C1CCC', 'C' * 5001):
        with pytest.raises(ValueError):
            m.preview(text)
    with pytest.raises(ValueError):
        m.search('CC', 'exact', 'gine', 10, True)
    monkeypatch.setattr(m, 'WEIGHTS', tmp_path / 'absent.pt')
    assert not m.available()
    with pytest.raises(RuntimeError):
        m.search('CC', 'similarity', 'gine', 10, False)
