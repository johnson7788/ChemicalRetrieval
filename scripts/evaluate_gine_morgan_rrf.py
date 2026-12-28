#!/usr/bin/env python3
"""Rank-level fusion (RRF) of GINE SupCon and Morgan top-20 on entity validation."""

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


def main():
    ents = [MoleculeEntity.from_dict(json.loads(l)) for l in Path("data/pubchem_100k/entities.jsonl").open()]
    ids = [e.entity_id for e in ents]; idx = {e: i for i, e in enumerate(ids)}
    splits = json.loads(Path("data/pubchem_100k/splits.json").read_text())
    sc = splits["scaffold_by_entity"]; code = {s: i for i, s in enumerate(sorted(set(sc.values())))}
    labels = np.array([code[sc[e]] for e in ids]); counts = np.bincount(labels)
    q = np.array([idx[e] for e in splits["entity_split"]["val"]]); q = q[counts[labels[q]] - 1 > 0]
    fp = MorganEncoder().encode_entities(ents).astype(np.float32); fsum = fp.sum(1)
    graphs = GraphFeaturizer().featurize_entities(ents)
    ck = torch.load("artifacts/scale_gine_super/entity_level_pretrained_seed42_e5_lr0.0003_T0.1.pt", map_location="cpu", weights_only=False)
    model = MolecularGraphEncoder(GraphEncoderConfig(**ck["model_config"])); model.load_state_dict(ck["state_dict"])
    z = embed_graphs(model, graphs, batch_size=512).detach().cpu().numpy()
    z = z / np.maximum(np.linalg.norm(z, axis=1, keepdims=True), 1e-12)
    K = 20
    out = {"name": "gine-morgan-rrf-val-v1", "n_queries": len(q), "K": K, "rrf_k": 60, "metrics": {}}
    for rrf_k in (10, 60, 200):
        same = 0; tani = 0; same5 = 0; tani5 = 0
        for st in range(0, len(q), 256):
            en = min(st + 256, len(q)); qi = q[st:en]
            gs = z[qi] @ z.T
            inter = fp[qi] @ fp.T
            union = fsum[qi, None] + fsum[None, :] - inter
            ts = np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)
            gs[np.arange(en-st), qi] = -1
            ts[np.arange(en-st), qi] = -1
            gtop = np.argpartition(-gs, K, axis=1)[:, :K]
            ttop = np.argpartition(-ts, K, axis=1)[:, :K]
            gtop = np.take_along_axis(gtop, np.argsort(-np.take_along_axis(gs, gtop, 1), 1), 1)
            ttop = np.take_along_axis(ttop, np.argsort(-np.take_along_axis(ts, ttop, 1), 1), 1)
            for i in range(len(qi)):
                gr = {int(c): r for r, c in enumerate(gtop[i])}
                tr = {int(c): r for r, c in enumerate(ttop[i])}
                cand = sorted(set(gr) | set(tr), key=lambda c: -(1/(rrf_k + gr.get(c, 1000)) + 1/(rrf_k + tr.get(c, 1000))))
                top1 = cand[0]
                same += int(labels[top1] == labels[qi[i]])
                tani += int(ts[i, top1] >= .7)
                same5 += int(any(labels[c] == labels[qi[i]] for c in cand[:5]))
                tani5 += int(any(ts[i, c] >= .7 for c in cand[:5]))
        m = {"same1": round(same/len(q), 4), "same5": round(same5/len(q), 4),
             "tani1": round(tani/len(q), 4), "tani5": round(tani5/len(q), 4)}
        out["metrics"][str(rrf_k)] = m
        print(rrf_k, m, flush=True)
    Path("reports/scale_gine_morgan_rrf_val.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
