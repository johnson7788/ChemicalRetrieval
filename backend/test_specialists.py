import json
import subprocess

import pytest
from rdkit import Chem

from backend import specialists as s


def test_fingerprint_uses_real_record_and_ignores_conditions():
    item = s.example()
    hits = s.reaction(**item, model='fingerprint', limit=3)
    assert hits == s.reaction(item['reactants'][::-1], 'ignored', 'fingerprint', 3)
    with s.ORD.open() as stream:
        row = json.loads(next(stream))
    assert hits[0]['score'] == 1
    assert hits[0]['id'] == row['reaction_id']
    assert hits[0]['smiles'] == row['products'][0]
    assert hits[0]['svg'].startswith('<svg')


@pytest.mark.skipif(not s.available()['c1'], reason='local C1 weights required')
def test_c1_returns_distinct_products_and_record_fields():
    hits = s.reaction(**s.example(), model='c1', limit=3)
    assert len({h['smiles'] for h in hits}) == 3
    assert hits[0]['score'] >= hits[1]['score'] >= hits[2]['score']
    for h in hits:
        assert h['source'] == 'ORD' and h['reactants'] and h['conditions']
        assert h['weight'] > 0 and h['formula'] and Chem.MolFromSmiles(h['smiles'])


@pytest.mark.skipif(not s.available()['b3'], reason='B3 cache required')
def test_image_candidates():
    data = (s.ROOT / 'data/pubchem_100k/images/pubchem_CID1.png').read_bytes()
    a, b = s.image_search(data, 2)
    assert a['score'] >= b['score'] and a['id'] != b['id']
    assert a['id'].startswith('pubchem:CID') and 'B3' in a['match']


def test_error_handling():
    assert set(s.available()) == {'fingerprint', 'b3', 'c1', 'decimer'}
    for fn in (s.recognize, lambda data: s.image_search(data, 3)):
        with pytest.raises(ValueError):
            fn(b'not an image')
    for reactants, model, limit in [([], 'c1', 2), (['bad!'], 'fingerprint', 1),
                                    (['CC'], 'wrong', 1), (['CC'], 'c1', 0)]:
        with pytest.raises(ValueError):
            s.reaction(reactants, '', model, limit)


def test_decimer_timeout(monkeypatch):
    data = next((s.ROOT / 'data/sample/images').glob('*.png')).read_bytes()
    monkeypatch.setattr(s, 'available', lambda: {'decimer': True})

    def timeout(*args, **kwargs):
        raise subprocess.TimeoutExpired(args, 90)

    monkeypatch.setattr(s.subprocess, 'run', timeout)
    with pytest.raises(ValueError, match='超时'):
        s.recognize(data)
