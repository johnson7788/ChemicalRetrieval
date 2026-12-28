#!/usr/bin/env python3
"""B3 image->structure: exact top1, error categories and examples (finetuned model)."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors
from rdkit.Chem.Scaffolds import MurckoScaffold
from torch.nn import functional as F

from chemretrieval.encoders.graph import GraphEncoderConfig, GraphFeaturizer, MolecularGraphEncoder
from chemretrieval.encoders.image import StructureImageEncoder
from chemretrieval.schema import MoleculeEntity
from chemretrieval.training.pretrain import embed_graphs


def _norm(a):
    a = a.astype(np.float32)
    return a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-12)


def main() -> None:
    ents = [MoleculeEntity.from_dict(json.loads(l)) for l in Path("data/pubchem_100k/entities.jsonl").open()]
    ids = [e.entity_id for e in ents]; idx = {e: i for i, e in enumerate(ids)}
    v4 = json.loads(Path("data/pubchem_100k/splits_v4.json").read_text())["scaffold_split_v4"]
    qids = json.loads(Path("data/eval_v4/image_to_structure_val.json").read_text())["query_ids"]
    qidx = np.array([idx[e] for e in qids])
    ck = torch.load("artifacts/v4_image_alignment/finetune_seed42.pt", map_location="cpu", weights_only=False)
    img = StructureImageEncoder(output_dim=64, hidden_dim=96); img.load_state_dict(ck["image_state"]); img.eval()
    struct = MolecularGraphEncoder(GraphEncoderConfig(**ck["structure_config"])); struct.load_state_dict(ck["structure_state"]); struct.eval()
    u8 = np.load(".data_cache/v4_image64_u8.npy", mmap_mode="r")
    with torch.no_grad():
        zi = []
        for st in range(0, len(ids), 512):
            x = torch.from_numpy((np.asarray(u8[st:st+512]).astype(np.float32) / 255.0 - .5) / .5).unsqueeze(1)
            zi.append(F.normalize(img(x), dim=-1).numpy())
        zi = _norm(np.concatenate(zi)); graphs = GraphFeaturizer().featurize_entities(ents)
        zs = _norm(embed_graphs(struct, graphs, batch_size=512).detach().cpu().numpy())
    top1 = np.zeros(len(qidx), dtype=np.int64)
    for st in range(0, len(qidx), 128):
        qi = qidx[st:st+128]; sim = zi[qi] @ zs.T
        top1[st:st+len(qi)] = sim.argmax(1)
    hit = top1 == qidx; wrong = np.flatnonzero(~hit)
    cats = Counter(); examples = []; example_counts = Counter()
    for w in wrong:
        a = ents[qidx[w]].canonical_smiles; b = ents[top1[w]].canonical_smiles
        ma = Chem.MolFromSmiles(a); mb = Chem.MolFromSmiles(b)
        noa = Chem.MolToSmiles(ma, isomericSmiles=False); nob = Chem.MolToSmiles(mb, isomericSmiles=False)
        fa = rdMolDescriptors.CalcMolFormula(ma); fb = rdMolDescriptors.CalcMolFormula(mb)
        ca = Chem.FindMolChiralCenters(ma, includeUnassigned=True); cb = Chem.FindMolChiralCenters(mb, includeUnassigned=True)
        ba = Counter(x.GetBondType().name for x in ma.GetBonds()); bb = Counter(x.GetBondType().name for x in mb.GetBonds())
        sa = MurckoScaffold.MurckoScaffoldSmiles(mol=ma) if ma else ""; sb = MurckoScaffold.MurckoScaffoldSmiles(mol=mb) if mb else ""
        if noa == nob: cat = "chirality_stereo_only"
        elif fa == fb and ba == bb: cat = "other_connectivity"
        elif fa == fb: cat = "bond_type_diff"
        else: cat = "substituent_or_formula_diff"
        cats[cat] += 1
        if example_counts[cat] < 5:
            examples.append({"query_id": qids[w], "predicted_id": ids[top1[w]],
                             "query_smiles": a, "predicted_smiles": b, "category": cat,
                             "formula_equal": fa == fb, "chiral_centers_query": ca,
                             "chiral_centers_pred": cb, "bond_type_equal": ba == bb,
                             "scaffold_equal": sa == sb})
            example_counts[cat] += 1
    report = {"name": "v4-b3-image-error-analysis-v1", "n_queries": len(qidx),
              "top1_exact": round(float(hit.mean()), 4), "top1_exact_count": int(hit.sum()),
              "top5_exact": None, "n_wrong": len(wrong),
              "categories": dict(cats),
              "note": "exact=top1 candidate equals query entity; bond type uses bond counts not mapping; chirality if same non-isomeric canonical smiles",
              "examples": examples[:30]}
    # top5 too
    hits5 = np.zeros(len(qidx), bool)
    for st in range(0, len(qidx), 128):
        sim = zi[qidx[st:st+128]] @ zs.T
        top = np.argpartition(-sim, 4, axis=1)[:, :5]
        hits5[st:st+len(top)] = np.any(top == qidx[st:st+len(top), None], axis=1)
    report["top5_exact"] = round(float(hits5.mean()), 4)
    Path("reports/v4_image_error_analysis.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({k: report[k] for k in ("n_queries","top1_exact","top5_exact","categories")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
