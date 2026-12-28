#!/usr/bin/env python3
"""Weighted RRF scan on entity validation; save per-query arrays for best candidate."""

from __future__ import annotations

import json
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
    weights = [0, .1, .2, .3, .4, .5, .6, .7, .8, 1.0, 1.25, 1.5]
    acc = {w: {"same1": 0, "tani1": 0} for w in weights}
    per_query = {w: {"same": np.zeros(len(q), dtype=np.float32), "tani": np.zeros(len(q), dtype=np.float32)} for w in weights}
    for st in range(0, len(q), 256):
        en = min(st + 256, len(q)); qi = q[st:en]
        gs = z[qi] @ z.T
        inter = fp[qi] @ fp.T; union = fsum[qi, None] + fsum[None, :] - inter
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
            unionc = set(gr) | set(tr)
            for w in weights:
                cand = sorted(unionc, key=lambda c: -(w/(60 + gr.get(c, 1000)) + 1/(60 + tr.get(c, 1000))))
                c = cand[0]
                same = labels[c] == labels[qi[i]]
                tani = ts[i, c] >= .7
                acc[w]["same1"] += int(same); acc[w]["tani1"] += int(tani)
                per_query[w]["same"][st+i] = same; per_query[w]["tani"][st+i] = tani
        print("chunk", en, flush=True)
    out = {"name": "gine-morgan-rrf-weights-val-v1",
           "weights": {str(w): {k: round(v/len(q), 4) for k, v in acc[w].items()} for w in weights}}
    print(json.dumps(out, indent=2))
    Path("reports/scale_gine_morgan_rrf_weights_val.json").write_text(json.dumps(out, indent=2) + "\n")
    best = max(weights, key=lambda w: acc[w]["tani1"] + acc[w]["same1"] * .25)
    np.savez(".data_cache/scale_gine_morgan_rrf_val_best.npz",
             best_w=best, same=per_query[best]["same"], tani=per_query[best]["tani"])
    print("best", best, acc[best])


if __name__ == "__main__":
    main()
