#!/usr/bin/env python3
"""Tune GINE+Morgan score fusion on entity validation for both relevance definitions."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

from chemretrieval.encoders.graph import GraphEncoderConfig, GraphFeaturizer, MolecularGraphEncoder
from chemretrieval.fingerprints import MorganEncoder
from chemretrieval.schema import MoleculeEntity
from chemretrieval.training.pretrain import embed_graphs


def main() -> None:
    ents = [MoleculeEntity.from_dict(json.loads(l)) for l in Path("data/pubchem_100k/entities.jsonl").open()]
    ids = [e.entity_id for e in ents]
    idx = {e: i for i, e in enumerate(ids)}
    splits = json.loads(Path("data/pubchem_100k/splits.json").read_text())
    sc = splits["scaffold_by_entity"]
    code = {s: i for i, s in enumerate(sorted(set(sc.values())))}
    labels = np.array([code[sc[e]] for e in ids])
    counts = np.bincount(labels)
    q = np.array([idx[e] for e in splits["entity_split"]["val"]])
    q = q[counts[labels[q]] - 1 > 0]
    fp = MorganEncoder().encode_entities(ents).astype(np.float32)
    fsum = fp.sum(1)
    graphs = GraphFeaturizer().featurize_entities(ents)
    ck = torch.load(
        "artifacts/scale_gine_super/entity_level_pretrained_seed42_e5_lr0.0003_T0.1.pt",
        map_location="cpu", weights_only=False,
    )
    model = MolecularGraphEncoder(GraphEncoderConfig(**ck["model_config"]))
    model.load_state_dict(ck["state_dict"])
    z = embed_graphs(model, graphs, batch_size=512).detach().cpu().numpy()
    z = z / np.maximum(np.linalg.norm(z, axis=1, keepdims=True), 1e-12)
    alphas = [round(i / 20, 2) for i in range(21)]
    acc = {a: {"same1": 0, "tani1": 0, "tani5": 0, "tani10": 0} for a in alphas}
    for st in range(0, len(q), 256):
        en = min(st + 256, len(q))
        qi = q[st:en]
        gsim = z[qi] @ z.T
        inter = fp[qi] @ fp.T
        union = fsum[qi, None] + fsum[None, :] - inter
        tsim = np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)
        for a in alphas:
            sim = a * gsim + (1 - a) * tsim
            sim[np.arange(en - st), qi] = -1
            top = np.argpartition(-sim, 9, axis=1)[:, :10]
            s = np.take_along_axis(sim, top, axis=1)
            top = np.take_along_axis(top, np.argsort(-s, axis=1), axis=1)
            same = labels[top[:, 0]] == labels[qi]
            # Tanimoto threshold relevance on the fused ranking's top-10 slots
            tf = tsim[np.arange(en - st)[:, None], top]
            acc[a]["same1"] += int(same.sum())
            acc[a]["tani1"] += int((tf[:, :1] >= 0.7).any(1).sum())
            acc[a]["tani5"] += int((tf[:, :5] >= 0.7).any(1).sum())
            acc[a]["tani10"] += int((tf[:, :10] >= 0.7).any(1).sum())
    out = {"name": "gine-morgan-score-fusion-val-v1", "n_queries": len(q), "alphas": {}}
    for a in alphas:
        out["alphas"][str(a)] = {k: round(v / len(q), 4) for k, v in acc[a].items()}
        print(a, out["alphas"][str(a)], flush=True)
    Path("reports/scale_gine_morgan_fusion_val.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
