#!/usr/bin/env python3
"""Evaluate Morgan Tanimoto same-scaffold baseline on the frozen V4 manifest."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from chemretrieval.fingerprints import MorganEncoder
from chemretrieval.retrieval.metrics import bootstrap_ci
from chemretrieval.schema import MoleculeEntity


def main() -> None:
    ents = [MoleculeEntity.from_dict(json.loads(l)) for l in Path("data/pubchem_100k/entities.jsonl").open()]
    ids = [e.entity_id for e in ents]; idx = {e: i for i, e in enumerate(ids)}
    fp = MorganEncoder().encode_entities(ents).astype(np.float32); ns = fp.sum(1)
    out = {"name": "v4-morgan-structure-baseline-v1", "direction": "structure_to_structure_scaffold",
           "candidate_library": "data/eval_v4/candidate_library.json all_100k", "splits": {}}
    for split in ("val", "test"):
        m = json.loads(Path(f"data/eval_v4/structure_to_structure_scaffold_{split}.json").read_text())
        qs = list(m["positives"]); qidx = np.array([idx[q] for q in qs])
        hits = {k: np.zeros(len(qs), np.float32) for k in (1, 5, 10)}
        rr = np.zeros(len(qs), np.float32)
        for st in range(0, len(qidx), 256):
            en = min(st + 256, len(qidx)); q = qidx[st:en]
            inter = fp[q] @ fp.T
            union = ns[q, None] + ns[None, :] - inter
            sim = np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)
            sim[np.arange(en - st), q] = -1
            top = np.argpartition(-sim, 9, axis=1)[:, :10]
            top = np.take_along_axis(top, np.argsort(-np.take_along_axis(sim, top, 1), 1), 1)
            rel = np.zeros((len(q), 10), bool)
            for i, qid in enumerate(q[::1]):
                pos = set(m["positives"][qs[st + i]])
                rel[i] = [ids[t] in pos for t in top[i]]
            for k in (1, 5, 10):
                hits[k][st:en] = rel[:, :k].any(1)
            first = np.argmax(rel, 1)
            rr[st:en] = np.where(rel.any(1), 1 / (first + 1), 0)
        res = {"n_valid": len(qs), "hit@1": round(float(hits[1].mean()), 6),
               "hit@5": round(float(hits[5].mean()), 6), "hit@10": round(float(hits[10].mean()), 6),
               "mrr@10": round(float(rr.mean()), 6),
               "ci_hit@1": bootstrap_ci(hits[1].tolist(), n_resamples=1000, seed=20261224)}
        out["splits"][split] = res
        print(split, res["hit@1"], res["hit@5"], res["hit@10"], res["mrr@10"])
    Path("reports/v4_morgan_structure_baseline.json").write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
