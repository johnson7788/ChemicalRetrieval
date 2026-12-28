#!/usr/bin/env python3
"""B3 image robustness: original, RDKit re-renders (resolution), BW/thick style."""

from __future__ import annotations

import io
import json
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from rdkit import Chem
from rdkit.Chem.Draw import rdMolDraw2D
from torch.nn import functional as F

from chemretrieval.encoders.graph import GraphEncoderConfig, GraphFeaturizer, MolecularGraphEncoder
from chemretrieval.encoders.image import StructureImageEncoder
from chemretrieval.schema import MoleculeEntity
from chemretrieval.training.pretrain import embed_graphs

IDS = None


def _norm(a):
    a = a.astype(np.float32)
    return a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-12)


def _to_tensor(u8):
    x = torch.from_numpy((u8.astype(np.float32) / 255.0 - .5) / .5)
    return x.unsqueeze(1)


def _render(smiles, size, bw=False, thick=False):
    mol = Chem.MolFromSmiles(smiles)
    Chem.AssignStereochemistry(mol, cleanIt=True, force=True)
    d = rdMolDraw2D.MolDraw2DCairo(size, size)
    opts = d.drawOptions()
    if bw: opts.useBWAtomPalette()
    if thick: opts.bondLineWidth = 3
    d.DrawMolecule(mol); d.FinishDrawing()
    with Image.open(io.BytesIO(d.GetDrawingText())) as im:
        return np.asarray(im.convert("L").resize((64, 64)), dtype=np.uint8)


def normalize(z):
    return _norm(z)


def main() -> None:
    ents = [MoleculeEntity.from_dict(json.loads(l)) for l in Path("data/pubchem_100k/entities.jsonl").open()]
    ids = [e.entity_id for e in ents]; idx = {e: i for i, e in enumerate(ids)}
    v4 = json.loads(Path("data/pubchem_100k/splits_v4.json").read_text())["scaffold_split_v4"]
    all_val = json.loads(Path("data/eval_v4/image_to_structure_val.json").read_text())["query_ids"]
    qids = random.Random(20261225).sample(all_val, 1000)
    qidx = np.array([idx[e] for e in qids])
    smiles = [ents[idx[e]].canonical_smiles for e in qids]
    u8 = np.load(".data_cache/v4_image64_u8.npy", mmap_mode="r")
    variants = {
        "original_160": lambda s: None,
        "rdkit_default_160": lambda s: _render(s, 160),
        "rdkit_default_128": lambda s: _render(s, 128),
        "rdkit_default_64": lambda s: _render(s, 64),
        "rdkit_bw_thick_128": lambda s: _render(s, 128, bw=True, thick=True),
    }
    # build arrays one variant at a time
    ck_f = torch.load("artifacts/v4_image_alignment/frozen_seed42.pt", map_location="cpu", weights_only=False)
    ck_t = torch.load("artifacts/v4_image_alignment/finetune_seed42.pt", map_location="cpu", weights_only=False)
    img_f = StructureImageEncoder(output_dim=64, hidden_dim=96); img_f.load_state_dict(ck_f["image_state"]); img_f.eval()
    img_t = StructureImageEncoder(output_dim=64, hidden_dim=96); img_t.load_state_dict(ck_t["image_state"]); img_t.eval()
    struct_t = MolecularGraphEncoder(GraphEncoderConfig(**ck_t["structure_config"])); struct_t.load_state_dict(ck_t["structure_state"]); struct_t.eval()
    graphs = GraphFeaturizer().featurize_entities(ents)
    zs_f = np.load(".data_cache/v4_gine_super_seed42_emb.npy").astype(np.float32)
    with torch.no_grad():
        zs_t = _norm(embed_graphs(struct_t, graphs, batch_size=512).detach().cpu().numpy())
    out = {"name": "v4-b3-style-resolution-eval-v1", "subset_n": 1000, "seed": 20261225,
           "split": "scaffold_split_v4.val subset (sample of image_to_structure_val)",
           "external_images": "not available (data/sample/images is same RDKit generator; not independent)",
           "variants": {}}
    for vname, fn in variants.items():
        if vname == "original_160":
            arr = np.asarray(u8[qidx])
        else:
            arr = np.stack([fn(s) for s in smiles])
        tf = _to_tensor(arr)
        with torch.no_grad():
            zf = F.normalize(img_f(tf), dim=-1).numpy()
            zt = F.normalize(img_t(tf), dim=-1).numpy()
        rec = {}
        for name, qz, zs in (("frozen", zf, zs_f), ("finetune", zt, zs_t)):
            sim = qz @ zs.T
            top = np.argpartition(-sim, 10, axis=1)[:, :11]
            top = np.take_along_axis(top, np.argsort(-np.take_along_axis(sim, top, 1), 1), 1)
            hit = np.array([top[i, 0] == qidx[i] for i in range(len(qidx))], dtype=np.float32)
            hit5 = np.array([qidx[i] in top[i, :5] for i in range(len(qidx))], dtype=np.float32)
            rec[name] = {"hit@1_exact": round(float(hit.mean()), 4), "hit@5_exact": round(float(hit5.mean()), 4)}
        out["variants"][vname] = rec
        print(vname, rec, flush=True)
    Path("reports/v4_image_style_eval.json").write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
