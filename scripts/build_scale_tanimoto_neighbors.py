#!/usr/bin/env python3
"""Precompute Morgan top-10 neighbors for entity-train (for neighbor-aware training)."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from chemretrieval.fingerprints import MorganEncoder
from chemretrieval.schema import MoleculeEntity


def main() -> None:
    t0 = time.time()
    ents = [MoleculeEntity.from_dict(json.loads(l)) for l in Path("data/pubchem_100k/entities.jsonl").open()]
    ids = [e.entity_id for e in ents]
    idx = {e: i for i, e in enumerate(ids)}
    splits = json.loads(Path("data/pubchem_100k/splits.json").read_text())
    train_idx = np.array([idx[e] for e in splits["entity_split"]["train"]], dtype=np.int64)
    fp = MorganEncoder().encode_entities(ents).astype(np.float32)
    X = fp[train_idx]
    sums = X.sum(1)
    n = len(X)
    top_idx = np.zeros((n, 10), dtype=np.int32)
    top_val = np.zeros((n, 10), dtype=np.float32)
    for st in range(0, n, 2048):
        en = min(st + 2048, n)
        inter = X[st:en] @ X.T
        union = sums[st:en, None] + sums[None, :] - inter
        sim = np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)
        sim[np.arange(en - st), np.arange(st, en)] = -1
        ti = np.argpartition(-sim, 9, axis=1)[:, :10]
        sv = np.take_along_axis(sim, ti, axis=1)
        order = np.argsort(-sv, axis=1)
        top_idx[st:en] = np.take_along_axis(ti, order, axis=1)
        top_val[st:en] = np.take_along_axis(sv, order, axis=1)
        if (st // 2048) % 5 == 0:
            print(f"{st}/{n} {round(time.time()-t0,1)}s", flush=True)
    ck = Path(".data_cache/tanimoto_train_top10.npz")
    np.savez(ck, indices=top_idx, values=top_val, train_idx=train_idx)
    stats = {
        "n_train": n,
        "n_anchors_with_top1_ge_0.7": int((top_val[:, 0] >= .7).sum()),
        "n_anchors_with_any_top10_ge_0.7": int((top_val >= .7).any(1).sum()),
        "n_anchors_with_top1_ge_0.8": int((top_val[:, 0] >= .8).sum()),
        "top1_sim_median": float(np.median(top_val[:, 0])),
        "top1_sim_mean": float(top_val[:, 0].mean()),
        "n_top10_ge_0.7_pairs": int((top_val >= .7).sum()),
        "n_top10_ge_0.8_pairs": int((top_val >= .8).sum()),
        "n_top10_ge_0.5_pairs": int((top_val >= .5).sum()),
        "top10_mean": float(top_val.mean()),
    }
    Path("reports/scale_gine_train_neighbors_stats.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(stats)


if __name__ == "__main__":
    main()
