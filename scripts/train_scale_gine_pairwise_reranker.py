#!/usr/bin/env python3
"""Learn a tiny pairwise logistic reranker over Morgan top10 candidates (train -> val)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from chemretrieval.encoders.graph import GraphEncoderConfig, GraphFeaturizer, MolecularGraphEncoder
from chemretrieval.fingerprints import MorganEncoder
from chemretrieval.schema import MoleculeEntity
from chemretrieval.training.pretrain import embed_graphs


def _fit(Xtr, ytr, epochs=200):
    mu = Xtr.mean(0); sd = Xtr.std(0); sd[sd < 1e-6] = 1
    xt = torch.from_numpy(((Xtr - mu) / sd).astype(np.float32))
    yt = torch.from_numpy(ytr.astype(np.float32))
    model = nn.Linear(Xtr.shape[1], 1)
    opt = torch.optim.Adam(model.parameters(), lr=0.05)
    for _ in range(epochs):
        opt.zero_grad(); loss = F.binary_cross_entropy_with_logits(model(xt).squeeze(1), yt)
        loss.backward(); opt.step()
    return model, mu, sd


def _score(model, mu, sd, X):
    return model(torch.from_numpy(((X - mu) / sd).astype(np.float32))).squeeze(1).detach().numpy()


def main():
    ents = [MoleculeEntity.from_dict(json.loads(l)) for l in Path("data/pubchem_100k/entities.jsonl").open()]
    ids = [e.entity_id for e in ents]; idx = {e: i for i, e in enumerate(ids)}
    splits = json.loads(Path("data/pubchem_100k/splits.json").read_text())
    sc = splits["scaffold_by_entity"]; code = {s: i for i, s in enumerate(sorted(set(sc.values())))}
    labels = np.array([code[sc[e]] for e in ids]); counts = np.bincount(labels)
    train_idx = np.array([idx[e] for e in splits["entity_split"]["train"]])
    val_idx = np.array([idx[e] for e in splits["entity_split"]["val"]])
    qval = val_idx[counts[labels[val_idx]] - 1 > 0]
    graphs = GraphFeaturizer().featurize_entities(ents)
    ck = torch.load("artifacts/scale_gine_super/entity_level_pretrained_seed42_e5_lr0.0003_T0.1.pt", map_location="cpu", weights_only=False)
    model = MolecularGraphEncoder(GraphEncoderConfig(**ck["model_config"])); model.load_state_dict(ck["state_dict"])
    z = embed_graphs(model, graphs, batch_size=512).detach().cpu().numpy()
    z = z / np.maximum(np.linalg.norm(z, axis=1, keepdims=True), 1e-12)
    nb = np.load(".data_cache/tanimoto_train_top10.npz")
    top_idx, top_val, tr_ids = nb["indices"], nb["values"], nb["train_idx"]
    assert np.array_equal(tr_ids, train_idx)
    cand = train_idx[top_idx]
    gcos = (z[train_idx][:, None, :] * z[cand]).sum(2)
    rank = np.broadcast_to(np.arange(10)[None, :], gcos.shape)
    Xtr = np.stack([gcos, top_val, rank], -1).reshape(-1, 3).astype(np.float32)
    yst = (labels[cand] == labels[train_idx][:, None]).reshape(-1)
    ytt = (top_val >= .7).reshape(-1)
    yun = (yst | ytt)
    print("train pairs", Xtr.shape, "pos", yst.mean(), ytt.mean(), yun.mean(), flush=True)
    # validation candidates are the same definition: Morgan top10 via fp
    fp = MorganEncoder().encode_entities(ents).astype(np.float32); fsum = fp.sum(1)
    vtop = np.zeros((len(qval), 10), dtype=np.int32); vval = np.zeros((len(qval), 10), dtype=np.float32)
    for st in range(0, len(qval), 256):
        en = min(st + 256, len(qval)); qi = qval[st:en]
        inter = fp[qi] @ fp.T; union = fsum[qi, None] + fsum[None, :] - inter
        ts = np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)
        ts[np.arange(en - st), qi] = -1
        ti = np.argpartition(-ts, 9, axis=1)[:, :10]
        sv = np.take_along_axis(ts, ti, axis=1)
        order = np.argsort(-sv, axis=1)
        vtop[st:en] = np.take_along_axis(ti, order, axis=1); vval[st:en] = np.take_along_axis(sv, order, axis=1)
    vcand = vtop; vq = qval[:, None]
    vgcos = (z[vq] * z[vcand]).sum(2)
    vrank = np.broadcast_to(np.arange(10)[None, :], vgcos.shape)
    Xva = np.stack([vgcos, vval, vrank], -1).reshape(-1, 3).astype(np.float32)
    vsame = (labels[vcand] == labels[vq]).reshape(-1)
    vtani = (vval >= .7).reshape(-1)
    base_same = vsame.reshape(-1, 10)[:, 0].mean(); base_tani = vtani.reshape(-1, 10)[:, 0].mean()
    out = {"name": "scale-gine-pairwise-reranker-val-v1", "n_val": len(qval), "train_pairs": len(Xtr),
           "baseline_top1": {"same1": round(float(base_same), 4), "tani1": round(float(base_tani), 4)},
           "models": {}}
    for name, y in [("same", yst), ("tani", ytt), ("union", yun)]:
        m, mu, sd = _fit(Xtr, y)
        sc = _score(m, mu, sd, Xva).reshape(-1, 10)
        top = sc.argmax(1)
        rs = vsame.reshape(-1, 10)[np.arange(len(qval)), top]
        rt = vtani.reshape(-1, 10)[np.arange(len(qval)), top]
        out["models"][name] = {"same1": round(float(rs.mean()), 4), "tani1": round(float(rt.mean()), 4)}
        print(name, out["models"][name], flush=True)
    Path("reports/scale_gine_pairwise_reranker_val.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
