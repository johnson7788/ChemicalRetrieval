"""Local PubChem structure search. Row numbers always refer to entities.jsonl order."""

from functools import lru_cache
import hashlib
import json
from pathlib import Path
from threading import RLock

import numpy as np
from rdkit import Chem, DataStructs
from rdkit.Chem import Descriptors, rdFingerprintGenerator, rdMolDescriptors, rdSubstructLibrary
from rdkit.Chem.Draw import rdMolDraw2D

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data/pubchem_100k/entities.jsonl'
WEIGHTS = ROOT / 'artifacts/v4_gine_super/v4_scaffold_pretrained_seed42_e5.pt'
CACHE = ROOT / '.data_cache/v4_gine_super_seed42_emb.npy'
# The offline array has no embedded IDs. Only reuse this known model/data/row-order triple.
_HASHES = ('a62b0c681c568c51e0955b19d13666619ed4ab566c2657ca3a8556b042ba23f9',
           '3b60bd42f2a87fbfaf052aadb3df1c67e4ce2d73423aa34dfbc6a661520a38c4',
           '44003b49d13f99032829d6ade04d1c268e491964d3a354356eaf6e1a98ea2af2')
_LOCK = RLock()
_FP = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048, includeChirality=True)


@lru_cache(maxsize=1)
def _records():
    rows, exact = [], {}
    with DATA.open(encoding='utf-8') as stream:
        for line in stream:
            e = json.loads(line)
            smi = e['canonical_smiles']
            exact.setdefault(smi, []).append(len(rows))
            rows.append(dict(id=e['entity_id'], name=e.get('name') or e.get('iupac_name') or e['entity_id'],
                             smiles=smi, formula=e.get('molecular_formula'), weight=e.get('molecular_weight'),
                             source=e['source']))
    return rows, exact


def _parse(query, mode):
    if mode not in ('exact', 'similarity', 'substructure'):
        raise ValueError('不支持的结构检索模式')
    if not isinstance(query, str) or not query.strip() or len(query) > 5000:
        raise ValueError('请输入有效结构，最多 5000 个字符')
    query = query.strip()
    params = Chem.SmilesParserParams()
    params.parseName = params.allowCXSMILES = False
    mol = Chem.MolFromSmiles(query, params)
    if mode == 'substructure':
        sp = Chem.SmartsParserParams()
        sp.parseName = sp.allowCXSMILES = False
        pattern = Chem.MolFromSmarts(query, sp)
        if pattern is not None and pattern.GetNumAtoms():
            return query, pattern, mol
    if mol is None or not mol.GetNumAtoms() or '*' in query:
        raise ValueError('结构格式无效，请检查 SMILES 或子结构 SMARTS')
    return Chem.MolToSmiles(mol), mol, mol


def _svg(mol, pattern=None):
    drawer = rdMolDraw2D.MolDraw2DSVG(420, 260)
    atoms, bonds = [], []
    if pattern is not None:
        atoms = list(mol.GetSubstructMatch(pattern, useChirality=True))
        bonds = [mol.GetBondBetweenAtoms(atoms[b.GetBeginAtomIdx()], atoms[b.GetEndAtomIdx()]).GetIdx()
                 for b in pattern.GetBonds()]
        drawer.drawOptions().setHighlightColour((1., .78, .32))
    drawer.DrawMolecule(mol, highlightAtoms=atoms, highlightBonds=bonds)
    drawer.FinishDrawing()
    svg = drawer.GetDrawingText()
    return svg[svg.index('<svg'):]


def preview(query: str, mode: str = 'exact') -> dict:
    smiles, pattern, mol = _parse(query, mode)
    if mode == 'substructure':
        return dict(smiles=smiles, svg=_svg(pattern), formula=None, weight=None)
    return dict(smiles=smiles, svg=_svg(mol), formula=rdMolDescriptors.CalcMolFormula(mol),
                weight=round(Descriptors.MolWt(mol), 3))


def lookup(index: int) -> dict:
    with _LOCK:
        rows, _ = _records()
    if not 0 <= index < len(rows):
        raise IndexError('分子行号超出范围')
    row = rows[index]
    return dict(row, svg=_svg(Chem.MolFromSmiles(row['smiles'])), score=None, match='库内记录')


@lru_cache(maxsize=1)
def _subindex():
    holder = rdSubstructLibrary.CachedSmilesMolHolder()
    for row in _records()[0]:
        holder.AddSmiles(row['smiles'])
    return rdSubstructLibrary.SubstructLibrary(holder)


@lru_cache(maxsize=1)
def _fingerprints():
    return [_FP.GetFingerprint(Chem.MolFromSmiles(r['smiles'])) for r in _records()[0]]


@lru_cache(maxsize=1)
def _gine():
    import torch
    from chemretrieval.encoders.graph import GraphEncoderConfig, GraphFeaturizer, MolecularGraphEncoder

    ck = torch.load(WEIGHTS, map_location='cpu', weights_only=True)
    net = MolecularGraphEncoder(GraphEncoderConfig(**ck['model_config']))
    net.load_state_dict(ck['state_dict'])
    return net.eval(), GraphFeaturizer(include_scaffold=False)


def available() -> bool:
    if not DATA.is_file() or not WEIGHTS.is_file():
        return False
    try:
        with _LOCK:
            _gine()
    except Exception:
        return False
    return True


def _encode(smiles):
    import torch
    from chemretrieval.encoders.graph import collate_graphs

    model, encoder = _gine()
    with torch.inference_mode():
        batch = collate_graphs([encoder.featurize_smiles(s) for s in smiles])
        return torch.nn.functional.normalize(model(batch)['mol_embedding'], dim=-1).numpy()


@lru_cache(maxsize=1)
def _vectors():
    rows = _records()[0]
    if CACHE.is_file() and all(hashlib.sha256(p.read_bytes()).hexdigest() == h
                               for p, h in zip((DATA, WEIGHTS, CACHE), _HASHES)):
        return np.load(CACHE, mmap_mode='r', allow_pickle=False)
    # Avoid retaining graph features for the entire library on a cold installation.
    return np.concatenate([_encode([r['smiles'] for r in rows[i:i + 512]])
                           for i in range(0, len(rows), 512)])


def search(query: str, mode: str, model: str, limit: int, exclude: bool) -> list[dict]:
    if type(limit) is not int or not 1 <= limit <= 100:
        raise ValueError('返回数量须为 1 到 100 的整数')
    valid = ('morgan', 'gine') if mode == 'similarity' else ('rdkit',)
    if model not in valid:
        raise ValueError('模型与检索模式不匹配')
    smiles, pattern, mol = _parse(query, mode)
    scores = highlight = None
    with _LOCK:
        rows, exact = _records()
        if mode == 'exact':
            indices = exact.get(smiles, [])[:limit]
            label = '精确匹配'
        elif mode == 'substructure':
            indices = list(_subindex().GetMatches(pattern, useChirality=True, numThreads=2, maxResults=limit))
            highlight = pattern
            label = '子结构匹配'
        else:
            if model == 'gine':
                if not available():
                    raise RuntimeError('GINE 模型不可用，请检查本地权重和 PyTorch 依赖')
                scores = np.clip(_vectors() @ _encode([smiles])[0], -1., 1.)
                label = 'GINE 余弦相似度'
            else:
                scores = np.asarray(DataStructs.BulkTanimotoSimilarity(_FP.GetFingerprint(mol), _fingerprints()))
                label = 'Morgan 指纹相似度'
            omitted = set(exact.get(smiles, [])) if exclude else set()
            order = np.argsort(-scores, kind='stable')[:limit + len(omitted)]
            indices = [int(i) for i in order if i not in omitted][:limit]
    return [dict(rows[i], svg=_svg(Chem.MolFromSmiles(rows[i]['smiles']), highlight),
                 score=None if scores is None else float(scores[i]), match=label) for i in indices]
