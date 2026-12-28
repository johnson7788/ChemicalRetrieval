#!/usr/bin/env python3
"""Threshold-constrained rerank on entity val: among candidates with T>=.7, pick by GINE."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from chemretrieval.encoders.graph import GraphEncoderConfig, GraphFeaturizer, MolecularGraphEncoder
from chemretrieval.fingerprints import MorganEncoder
from chemretrieval.schema import MoleculeEntity
from chemretrieval.training.pretrain import embed_graphs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="val", choices=["val", "test"])
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    ents = [MoleculeEntity.from_dict(json.loads(l)) for l in Path("data/pubchem_100k/entities.jsonl").open()]
    ids = [e.entity_id for e in ents]; idx = {e: i for i, e in enumerate(ids)}
    splits = json.loads(Path("data/pubchem_100k/splits.json").read_text())
    sc = splits["scaffold_by_entity"]; code = {s: i for i, s in enumerate(sorted(set(sc.values())))}
    labels = np.array([code[sc[e]] for e in ids]); counts = np.bincount(labels)
    q = np.array([idx[e] for e in splits["entity_split"][args.split]]); q = q[counts[labels[q]] - 1 > 0]
    fp = MorganEncoder().encode_entities(ents).astype(np.float32); fsum = fp.sum(1)
    graphs = GraphFeaturizer().featurize_entities(ents)
    ck = torch.load(f"artifacts/scale_gine_super/entity_level_pretrained_seed{args.seed}_e5_lr0.0003_T0.1.pt", map_location="cpu", weights_only=False)
    model = MolecularGraphEncoder(GraphEncoderConfig(**ck["model_config"])); model.load_state_dict(ck["state_dict"])
    z = embed_graphs(model, graphs, batch_size=512).detach().cpu().numpy()
    z = z / np.maximum(np.linalg.norm(z, axis=1, keepdims=True), 1e-12)
    K = 20
    same = {"morgan": [], "gine": [], "constrained": [], "fallback": []}
    tani = {"morgan": [], "gine": [], "constrained": [], "fallback": []}
    for st in range(0, len(q), 256):
        en = min(st + 256, len(q)); qi = q[st:en]
        gs = z[qi] @ z.T
        inter = fp[qi] @ fp.T
        union = fsum[qi, None] + fsum[None, :] - inter
        ts = np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)
        gs[np.arange(en-st), qi] = -1; ts[np.arange(en-st), qi] = -1
        for i in range(len(qi)):
            gt = np.argsort(-gs[i])[:K]; tt = np.argsort(-ts[i])[:K]
            m1 = tt[0]; g1 = gt[0]
            same["morgan"].append(labels[m1] == labels[qi[i]]); tani["morgan"].append(ts[i, m1] >= .7)
            same["gine"].append(labels[g1] == labels[qi[i]]); tani["gine"].append(ts[i, g1] >= .7)
            cand = set(gt.tolist()) | set(tt.tolist())
            good = [c for c in cand if ts[i, c] >= .7]
            if good:
                c = max(good, key=lambda c: gs[i, c])
            else:
                c = g1
            same["constrained"].append(labels[c] == labels[qi[i]]); tani["constrained"].append(ts[i, c] >= .7)
            # fallback: trust morgan whenever it has a threshold candidate
            if ts[i, m1] >= .7:
                same["fallback"].append(labels[m1] == labels[qi[i]]); tani["fallback"].append(True)
            else:
                same["fallback"].append(labels[g1] == labels[qi[i]]); tani["fallback"].append(ts[i, g1] >= .7)
    from chemretrieval.retrieval.metrics import bootstrap_ci
    out = {"name": "gine-threshold-constrained-rerank-val-v1", "n_queries": len(q), "results": {}}
    for k in same:
        s = np.array(same[k], dtype=float); t = np.array(tani[k], dtype=float)
        out["results"][k] = {"same1": round(float(s.mean()), 4), "tani1": round(float(t.mean()), 4),
                             "same_diff_vs_morgan": bootstrap_ci((s - np.array(same["morgan"], dtype=float)).tolist(), n_resamples=1000),
                             "tani_diff_vs_morgan": bootstrap_ci((t - np.array(tani["morgan"], dtype=float)).tolist(), n_resamples=1000)}
        print(k, out["results"][k]["same1"], out["results"][k]["tani1"])
    Path(f"reports/scale_gine_threshold_constrained_{args.split}_seed{args.seed}.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
