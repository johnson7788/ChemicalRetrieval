#!/usr/bin/env python3
"""C2: property-card and real-association-card retrieval alignment on V4."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from chemretrieval.encoders.text import TextEncoder, featurize_texts
from chemretrieval.schema import MoleculeEntity
from chemretrieval.training.losses import symmetric_infonce
from chemretrieval.training.pretrain import seed_everything


def _norm(a):
    a = a.astype(np.float32)
    return a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-12)


def _eval(q, c, qids, pos, ids):
    h = {k: np.zeros(len(qids), np.float32) for k in (1, 5, 10)}; rr = np.zeros(len(qids), np.float32)
    for st in range(0, len(qids), 128):
        sim = q[st:st+128] @ c.T
        top = np.argpartition(-sim, 9, axis=1)[:, :10]
        top = np.take_along_axis(top, np.argsort(-np.take_along_axis(sim, top, 1), 1), 1)
        for i in range(len(top)):
            rel = np.array([ids[t] in set(pos[qids[st+i]]) for t in top[i]])
            for k in (1, 5, 10): h[k][st+i] = rel[:k].any()
            rr[st+i] = 1 / (np.argmax(rel) + 1) if rel.any() else 0
    return {"n": len(qids), "hit@1": round(float(h[1].mean()), 4), "hit@5": round(float(h[5].mean()), 4),
            "hit@10": round(float(h[10].mean()), 4), "mrr@10": round(float(rr.mean()), 4)}


def main() -> None:
    ents = [MoleculeEntity.from_dict(json.loads(l)) for l in Path("data/pubchem_100k/entities.jsonl").open()]
    ids = [e.entity_id for e in ents]; idx = {e: i for i, e in enumerate(ids)}
    v4 = json.loads(Path("data/pubchem_100k/splits_v4.json").read_text()); sp = v4["scaffold_split_v4"]
    tr = np.array([idx[e] for e in sp["train"]]); val = [e for e in sp["val"]]
    zs = _norm(np.load(".data_cache/v4_gine_super_seed42_emb.npy").astype(np.float32))
    out = {"name": "v4-knowledge-alignment-val-v1", "structure_tower": "GINE+SupCon seed42 (B4 best control)",
           "tasks": {}}
    for task, fname in (("property", "data/pubchem_100k/knowledge_text_property.jsonl"),
                        ("association", "data/pubchem_100k/knowledge_text_assoc.jsonl")):
        rec = [json.loads(l) for l in Path(fname).open()]
        te = [r["entity_id"] for r in rec]; texts = [r["text"] for r in rec]
        e2i = {e: i for i, e in enumerate(te)}
        tf = featurize_texts(texts, dim=512)
        groups = defaultdict(list)
        for i, e in enumerate(te): groups[texts[i]].append(e)
        train_local = np.array([e2i[e] for e in sp["train"] if e in e2i])
        seed_everything(42)
        enc = TextEncoder(input_dim=512, hidden_dim=96, output_dim=64)
        opt = torch.optim.AdamW(enc.parameters(), lr=1e-3, weight_decay=1e-4)
        hist = []
        for ep in range(20):
            perm = torch.randperm(len(train_local)).numpy(); losses = []
            enc.train()
            for st in range(0, len(perm), 1024):
                bi = train_local[perm[st:st+1024]]
                zt = F.normalize(enc(tf[bi]), dim=-1)
                loss = symmetric_infonce(torch.from_numpy(zs[[idx[te[i]] for i in bi]]) @ zt.T, temperature=.07)
                opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); losses.append(float(loss))
            hist.append(float(np.mean(losses)))
        enc.eval()
        with torch.no_grad(): zt_all = _norm(F.normalize(enc(tf), dim=-1).numpy())
        qval = [e for e in val if e in e2i]
        # candidate pool is only the cards of this task; missing association is never a negative
        pos = {e: sorted(groups[texts[e2i[e]]]) for e in qval}
        ev = {}
        ev["structure_to_" + task] = _eval(zs[[idx[e] for e in qval]], zt_all, qval, pos, te)
        # candidate structures are all rich task entities
        ev[task + "_to_structure"] = _eval(zt_all[[e2i[e] for e in qval]], zs[[idx[e] for e in te]], qval, pos, te)
        out["tasks"][task] = {"n_cards": len(te), "n_unique_texts": len(groups),
                              "train_cards": len(train_local), "val_queries": len(qval),
                              "history_last_loss": round(hist[-1], 3), "val": ev}
        print(task, out["tasks"][task], flush=True)
    Path("reports/v4_knowledge_alignment_val.json").write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
