"""Local ORD record retrieval, image recognition and image-to-gallery search."""
from __future__ import annotations

import hashlib
import io
import json
import os
import subprocess
from functools import lru_cache, wraps
from importlib.util import find_spec
from pathlib import Path
from threading import Lock

import numpy as np
from rdkit import Chem, DataStructs
from rdkit.Chem import Descriptors, rdFingerprintGenerator, rdMolDescriptors
from rdkit.Chem.Draw import rdMolDraw2D

ROOT = Path(__file__).resolve().parents[1]
ORD = ROOT / 'data/reactions/ord_50k/reactions.jsonl'
C1 = ROOT / 'artifacts/v4_reaction_baseline/reaction_seed42.pt'
B3 = ROOT / 'artifacts/v4_image_alignment/finetune_seed42.pt'
GALLERY = ROOT / '.data_cache/v4_b3_finetune_emb.npy'
PYTHON = ROOT / '.venv-ocsr/bin/python'
CACHE = ROOT / '.ocsr_cache'
DECIMER = CACHE / 'DECIMER-V2/DECIMER_model'
_ocr_lock = Lock()


def available() -> dict[str, bool]:
    ml = find_spec('torch') is not None and find_spec('chemretrieval') is not None
    pil = find_spec('PIL') is not None
    return {
        'c1': ORD.is_file() and C1.is_file() and ml,
        'fingerprint': ORD.is_file(),
        'decimer': pil and os.access(PYTHON, os.X_OK) and all(
            (DECIMER / f).is_file() for f in ('saved_model.pb', 'assets/tokenizer_SMILES.pkl', 'variables/variables.index')),
        'b3': pil and ml and B3.is_file() and GALLERY.is_file(),
    }


def _public(fn):
    @wraps(fn)
    def call(*args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except ValueError:
            raise
        except Exception as exc:
            raise ValueError('本地模型或数据加载失败，请检查依赖、权重和索引') from exc
    return call


def _limit(n):
    if type(n) is not int or not 1 <= n <= 100:
        raise ValueError('返回数量应为 1 至 100 的整数')


def _record(row):
    from types import SimpleNamespace
    from chemretrieval.reaction_data import condition_text
    return {'reactants': list(row['reactants']), 'conditions': condition_text(SimpleNamespace(**row))}


@_public
def example() -> dict:
    with ORD.open(encoding='utf8') as f:
        return _record(json.loads(next(f)))


@lru_cache(maxsize=1)
def _records():
    with ORD.open(encoding='utf8') as f:
        return [json.loads(line) for line in f if line.strip()]


def _mol(smiles):
    if not isinstance(smiles, str) or not smiles.strip() or len(smiles) > 4096:
        raise ValueError('请提供有效的 SMILES')
    opts = Chem.SmilesParserParams()
    opts.parseName = False
    mol = Chem.MolFromSmiles(smiles.strip(), opts)
    if not mol or not 0 < mol.GetNumAtoms() <= 512:
        raise ValueError('SMILES 无法解析或分子过大')
    return mol


def _result(row, score, match):
    smi = row['products'][0]
    mol = _mol(smi)
    draw = rdMolDraw2D.MolDraw2DSVG(340, 220)
    draw.DrawMolecule(mol)
    draw.FinishDrawing()
    formula = rdMolDescriptors.CalcMolFormula(mol)
    svg = draw.GetDrawingText()
    return dict(id=row['reaction_id'], name=f'ORD 产物 · {formula}', smiles=smi,
                svg=svg[svg.index('<svg'):], formula=formula, weight=round(Descriptors.MolWt(mol), 3),
                source=row['source'], score=float(score), match=match, **_record(row))


_morgan = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048, includeChirality=True)


@lru_cache(maxsize=1)
def _fingerprints():
    # Fingerprints are OR-pooled across reactants, independent of reagent order.
    unique, groups = {}, {}
    for i, row in enumerate(_records()):
        groups.setdefault(tuple(sorted(row['reactants'])), []).append(i)
    fps = []
    for group in groups:
        fp = DataStructs.ExplicitBitVect(2048)
        for smi in group:
            if smi not in unique:
                unique[smi] = _morgan.GetFingerprint(_mol(smi))
            fp |= unique[smi]
        fps.append(fp)
    return fps, list(groups.values())


def _graphs(smiles):
    from chemretrieval.encoders.graph import GraphFeaturizer, collate_graphs
    featurizer = GraphFeaturizer()
    return collate_graphs([featurizer.featurize_smiles(s) for s in smiles])


@lru_cache(maxsize=1)
def _products():
    import torch
    from chemretrieval.encoders.graph import MolecularGraphEncoder, GraphEncoderConfig
    from chemretrieval.encoders.reaction import ReactionMatchingModel, ReactionEncoderConfig
    ck = torch.load(C1, map_location='cpu', weights_only=True)
    model = ReactionMatchingModel(MolecularGraphEncoder(GraphEncoderConfig(**ck['graph_config'])),
                                  ReactionEncoderConfig(**ck['reaction_config']))
    model.load_state_dict(ck['state_dict'])
    model.eval()
    rows = {}
    for row in _records():
        rows.setdefault(row['products'][0], []).append(row)
    keys = sorted(rows)
    with torch.inference_mode():
        gallery = torch.cat([model.encode_products(model.encode_molecules(_graphs(keys[i:i+256])))
                             for i in range(0, len(keys), 256)])
    return model, gallery, [rows[k] for k in keys]


@_public
def reaction(reactants: list[str], conditions: str, model: str, limit: int) -> list[dict]:
    _limit(limit)
    if model not in ('fingerprint', 'c1') or not available()[model]:
        raise ValueError('所选反应检索模型不可用')
    if not isinstance(reactants, list) or not 1 <= len(reactants) <= 32:
        raise ValueError('请输入 1 至 32 个反应物')
    if not isinstance(conditions, str) or len(conditions) > 4096:
        raise ValueError('反应条件应为不超过 4096 字符的文本')
    mols = [_mol(s) for s in reactants]
    if model == 'fingerprint':
        query = DataStructs.ExplicitBitVect(2048)
        for mol in mols:
            query |= _morgan.GetFingerprint(mol)
        fps, groups = _fingerprints()
        scores = DataStructs.BulkTanimotoSimilarity(query, fps)
        results = []
        for i in np.argsort(-np.asarray(scores), kind='stable'):
            if scores[i] <= 0:
                break
            for j in groups[i]:
                results.append(_result(_records()[j], scores[i], '反应物指纹 Tanimoto（不使用条件）'))
                if len(results) == limit:
                    return results
        return results

    import torch
    from chemretrieval.encoders.text import featurize_texts
    net, gallery, groups = _products()
    smiles = [Chem.MolToSmiles(m) for m in mols]
    with torch.inference_mode():
        context = net.encode_contexts(net.encode_molecules(_graphs(smiles)),
                                      torch.zeros(len(mols), dtype=torch.long),
                                      featurize_texts([conditions], dim=net.config.condition_dim))
        scores = (context @ gallery.T)[0].numpy()
    # The model scores products, not individual ORD rows. Return a real associated record.
    query_set = set(smiles)
    results = []
    for i in np.argsort(-scores, kind='stable')[:limit]:
        row = max(groups[i], key=lambda r: (len(query_set.intersection(r['reactants'])),
                                            _record(r)['conditions'] == conditions))
        results.append(_result(row, scores[i], 'C1 产物余弦相似度 · 关联记录'))
    return results


def _image(data):
    from PIL import Image, ImageOps
    if not isinstance(data, bytes) or not 0 < len(data) <= 10 * 1024**2:
        raise ValueError('图片为空或超过 10 MB')
    try:
        with Image.open(io.BytesIO(data), formats=('PNG', 'JPEG')) as src:
            if src.width * src.height > 12_000_000 or min(src.size) < 8:
                raise ValueError('图片尺寸不支持')
            rgba = ImageOps.exif_transpose(src).convert('RGBA')
            image = Image.new('RGB', rgba.size, 'white')
            image.paste(rgba, mask=rgba.getchannel('A'))
    except (OSError, Image.DecompressionBombError) as exc:
        raise ValueError('请上传完整的 PNG 或 JPEG 图片') from exc
    if len(set(image.convert('L').getextrema())) == 1:
        raise ValueError('图片中未检测到内容')
    return image


_PREDICT = '''
import sys, json, DECIMER, numpy as np
from PIL import Image
image = np.array(Image.open(sys.stdin.buffer).convert('RGB'))
print(json.dumps(DECIMER.predict_SMILES(image)))
'''


@_public
def recognize(data: bytes) -> str:
    image = _image(data)
    if not available()['decimer']:
        raise ValueError('本地 DECIMER 未安装或缺少识别权重')
    buf = io.BytesIO()
    image.save(buf, format='PNG')
    with _ocr_lock:
        try:
            result = subprocess.run([str(PYTHON), '-I', '-c', _PREDICT], input=buf.getvalue(),
                                    capture_output=True, timeout=90, check=True,
                                    env=dict(os.environ, PYSTOW_HOME=str(CACHE)))
            smiles = json.loads(result.stdout.splitlines()[-1])
        except subprocess.TimeoutExpired as exc:
            raise ValueError('DECIMER 识别超时') from exc
        except (subprocess.CalledProcessError, IndexError, ValueError) as exc:
            raise ValueError('识别失败，请更换清晰的单分子结构图') from exc
    return Chem.MolToSmiles(_mol(smiles))


@lru_cache(maxsize=1)
def _b3():
    import torch
    from backend.molecules import DATA
    from chemretrieval.encoders.image import StructureImageEncoder
    # The cached vector matrix has no row IDs. Reject any change to its data/weight triple.
    for file, expected in (
        (DATA, 'a62b0c681c568c51e0955b19d13666619ed4ab566c2657ca3a8556b042ba23f9'),
        (B3, '815fd81c4487fb7ee98f2fa2b54c0eb8c6f0705b4b0a14ed9026d6f2e46afed2'),
        (GALLERY, 'b4e2de1b1946310baff7b20d780f07131e53f2d9be85cf44219a40b76bb2728b'),
    ):
        with file.open('rb') as stream:
            if hashlib.file_digest(stream, 'sha256').hexdigest() != expected:
                raise ValueError('B3 索引、模型或分子库版本不匹配')
    ck = torch.load(B3, map_location='cpu', weights_only=True)
    net = StructureImageEncoder(output_dim=64, hidden_dim=96)
    net.load_state_dict(ck['image_state'])
    gallery = np.load(GALLERY, mmap_mode='r', allow_pickle=False)
    if gallery.shape != (100000, 64) or gallery.dtype != np.float32:
        raise ValueError('B3 向量索引与模型不匹配')
    return net.eval(), gallery


@_public
def image_search(data: bytes, limit: int) -> list[dict]:
    _limit(limit)
    image = _image(data)
    if not available()['b3']:
        raise ValueError('B3 模型或索引不可用')
    import torch
    from backend.molecules import lookup
    net, gallery = _b3()
    x = np.asarray(image.convert('L').resize((64, 64)), dtype=np.float32)
    with torch.inference_mode():
        query = net(torch.from_numpy((x / 255 - .5) / .5)[None, None])
        scores = gallery @ torch.nn.functional.normalize(query, dim=-1)[0].numpy()
    return [dict(lookup(int(i)), score=float(scores[i]), match='B3 图像相似候选（余弦）')
            for i in np.argsort(-scores, kind='stable')[:limit]]
