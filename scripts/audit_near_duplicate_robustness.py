#!/usr/bin/env python3
"""Check whether supervised-GINE gains survive excluding near-duplicate test queries."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from chemretrieval.fingerprints import MorganEncoder
from chemretrieval.retrieval.metrics import bootstrap_ci
from chemretrieval.schema import MoleculeEntity


def main() -> None:
    ents = [MoleculeEntity.from_dict(json.loads(l)) for l in Path("data/pubchem_100k/entities.jsonl").open()]
    ids = [e.entity_id for e in ents]
    idx = {e: i for i, e in enumerate(ids)}
    splits = json.loads(Path("data/pubchem_100k/splits.json").read_text())
    sc = splits["scaffold_by_entity"]
    code = {s: i for i, s in enumerate(sorted(set(sc.values())))}
    labels = np.array([code[sc[e]] for e in ids])
    counts = np.bincount(labels)
    fp = MorganEncoder().encode_entities(ents).astype(np.float32)
    fsum = fp.sum(1)
    train_idx = np.array([idx[e] for e in splits["scaffold_split"]["train"]])
    qidx = np.array([idx[e] for e in splits["scaffold_split"]["test"]])
    max_train = np.zeros(len(qidx), dtype=np.float32)
    for st in range(0, len(qidx), 256):
        qi = qidx[st : st + 256]
        inter = fp[qi] @ fp[train_idx].T
        union = fsum[qi, None] + fsum[train_idx][None, :] - inter
        sim = np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)
        max_train[st : st + 256] = sim.max(1)
    ok = counts[labels[qidx]] - 1 > 0
    y_m = np.array(json.loads(Path("reports/scale_gine_super_test.json").read_text())["protocols"]["scaffold_level"]["per_seed"][0]["raw_morgan_hit1"], dtype=bool)
    gys = [
        np.array(s["raw_hit1"], dtype=bool)
        for s in json.loads(Path("reports/scale_gine_super_test.json").read_text())["protocols"]["scaffold_level"]["per_seed"]
    ]
    y_g = np.mean(gys, 0) >= 0.5
    mt = max_train[ok]
    out = {"name": "near-duplicate-robustness-v1", "scope": "scaffold_level",
           "thresholds": {}}
    for label, mask in [
        ("all_eligible", np.ones(len(mt), dtype=bool)),
        ("lt_0.9", mt < 0.9),
        ("lt_0.8", mt < 0.8),
        ("lt_0.7", mt < 0.7),
        ("ge_0.9", mt >= 0.9),
        ("ge_0.8", mt >= 0.8),
    ]:
        if not mask.any():
            continue
        d = y_g[mask].astype(float) - y_m[mask].astype(float)
        out["thresholds"][label] = {
            "n": int(mask.sum()),
            "morgan_hit@1": round(float(y_m[mask].mean()), 4),
            "gine_sup_hit@1": round(float(y_g[mask].mean()), 4),
            "delta": round(float(d.mean()), 4),
            "delta_ci": bootstrap_ci(d.tolist(), n_resamples=1000, seed=20261224),
        }
    Path("reports/scale_gine_near_duplicate_robustness.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2) + "\n"
    )
    print(json.dumps(out["thresholds"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
