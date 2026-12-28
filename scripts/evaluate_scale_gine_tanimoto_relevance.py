#!/usr/bin/env python3
"""Separate relevance definition: Tanimoto-threshold retrieval for Morgan vs supervised GINE."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch

from chemretrieval.encoders.graph import GraphEncoderConfig, GraphFeaturizer, MolecularGraphEncoder
from chemretrieval.fingerprints import MorganEncoder
from chemretrieval.schema import MoleculeEntity
from chemretrieval.training.pretrain import embed_graphs

THRESHOLDS = (0.5, 0.7, 0.8)


def threshold_hits(qi, sim_chunk, query_fp, query_sum, fp, fsum, thresholds=THRESHOLDS, chunk=256):
    nq = len(qi)
    out = {str(t): {"hit@1": np.zeros(nq), "hit@5": np.zeros(nq), "hit@10": np.zeros(nq)} for t in thresholds}
    top_tani = np.zeros(nq)
    for st in range(0, nq, chunk):
        en = min(st + chunk, nq)
        sim = sim_chunk(st, en).copy()
        sim[np.arange(en - st), qi[st:en]] = -1
        # top10 candidates for each query
        top = np.argpartition(-sim, 9, axis=1)[:, :10]
        s = np.take_along_axis(sim, top, axis=1)
        top = np.take_along_axis(top, np.argsort(-s, axis=1), axis=1)
        qf = query_fp[st:en, None, :]
        cf = fp[top]
        inter = np.sum(qf * cf, axis=2)
        union = query_sum[st:en, None] + fsum[top] - inter
        tani = np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)
        top_tani[st:en] = tani[:, 0]
        for t in thresholds:
            rel = tani >= t
            for k in (1, 5, 10):
                out[str(t)][f"hit@{k}"][st:en] = rel[:, :k].any(1)
    return out, top_tani


def main() -> None:
    t0 = time.time()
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
    graphs = GraphFeaturizer().featurize_entities(ents)
    print("ready", round(time.time() - t0, 1), flush=True)
    out = {"name": "scale-gine-tanimoto-relevance-v1", "thresholds": list(THRESHOLDS), "protocols": {}}
    for scope, sk in (("entity_level", "entity_split"), ("scaffold_level", "scaffold_split")):
        qidx = np.array([idx[e] for e in splits[sk]["test"]])
        ok = counts[labels[qidx]] - 1 > 0  # same eligible queries as main evaluation
        qi = qidx[ok]
        qf = fp[qi]

        def morgan_chunk(st, en):
            inter = fp[qi[st:en]] @ fp.T
            union = fsum[qi[st:en], None] + fsum[None, :] - inter
            return np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)

        mhits, mtop = threshold_hits(qi, morgan_chunk, qf, fsum[qi], fp, fsum)
        p = {"eligible_query_count": len(qi),
             "morgan": {t: {k: round(float(v.mean()), 4) for k, v in d.items()} for t, d in mhits.items()},
             "morgan_top1_tanimoto_mean": round(float(mtop.mean()), 4)}
        for seed in (42, 43, 44):
            r = json.loads(Path(f"reports/scale_gine_super_{scope}_seed{seed}.json").read_text())
            ck = torch.load(r["checkpoint"], map_location="cpu", weights_only=False)
            model = MolecularGraphEncoder(GraphEncoderConfig(**ck["model_config"]))
            model.load_state_dict(ck["state_dict"])
            z = embed_graphs(model, graphs, batch_size=512).detach().cpu().numpy().astype(np.float32)
            z = z / np.maximum(np.linalg.norm(z, axis=1, keepdims=True), 1e-12)
            gh, gt = threshold_hits(qi, lambda st, en: z[qi[st:en]] @ z.T, qf, fsum[qi], fp, fsum)
            p.setdefault("gine_sup", {})
            p["gine_sup"][str(seed)] = {
                "by_threshold": {t: {k: round(float(v.mean()), 4) for k, v in d.items()} for t, d in gh.items()},
                "top1_tanimoto_mean": round(float(gt.mean()), 4),
            }
        out["protocols"][scope] = p
        print(scope, "morgan .7", p["morgan"]["0.7"], "gine42 .7", p["gine_sup"]["42"]["by_threshold"]["0.7"], flush=True)
    Path("reports/scale_gine_tanimoto_relevance.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2) + "\n"
    )
    print("wrote", round(time.time()-t0, 1), "s")


if __name__ == "__main__":
    main()
