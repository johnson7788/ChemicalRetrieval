#!/usr/bin/env python3
"""D2: per-query frozen GINE+SupCon test evaluation with paired and scaffold-cluster bootstrap."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from chemretrieval.encoders.graph import GraphEncoderConfig, GraphFeaturizer, MolecularGraphEncoder
from chemretrieval.fingerprints import MorganEncoder
from chemretrieval.schema import MoleculeEntity
from chemretrieval.training.pretrain import embed_graphs


def main() -> None:
    ents = [MoleculeEntity.from_dict(json.loads(l)) for l in Path("data/pubchem_100k/entities.jsonl").open()]
    ids = [e.entity_id for e in ents]; idx = {e: i for i, e in enumerate(ids)}
    v4 = json.loads(Path("data/pubchem_100k/splits_v4.json").read_text())
    m = json.loads(Path("data/eval_v4/structure_to_structure_scaffold_test.json").read_text())
    qids = list(m["positives"]); qi = np.array([idx[q] for q in qids]); n = len(qi)
    graphs = GraphFeaturizer().featurize_entities(ents)
    seeds = [42, 43, 44]; hits = {}; tops = {}; tie_hits = {}; tie_counts = {}
    for s in seeds:
        ck = torch.load(f"artifacts/v4_gine_super/v4_scaffold_pretrained_seed{s}_e5.pt", map_location="cpu", weights_only=False)
        model = MolecularGraphEncoder(GraphEncoderConfig(**ck["model_config"])); model.load_state_dict(ck["state_dict"]); model.eval()
        z = embed_graphs(model, graphs, batch_size=512).detach().cpu().numpy().astype(np.float32)
        z /= np.maximum(np.linalg.norm(z, axis=1, keepdims=True), 1e-12)
        h = np.zeros(n, np.uint8); top1 = np.zeros(n, np.int32)
        th = np.zeros(n, np.uint8); tc = np.zeros(n, np.int32)
        for st in range(0, n, 128):
            sim = z[qi[st:st+128]] @ z.T; sim[np.arange(len(sim)), qi[st:st+128]] = -1
            t1 = sim.argmax(1); top1[st:st+len(t1)] = t1
            h[st:st+len(t1)] = [ids[t] in set(m["positives"][qids[st+i]]) for i,t in enumerate(t1)]
            mx = sim.max(1)
            for i in range(len(sim)):
                tied = np.flatnonzero(sim[i] == mx[i]); tc[st+i] = len(tied)
                th[st+i] = any(ids[t] in set(m["positives"][qids[st+i]]) for t in tied)
        hits[s] = h; tops[s] = top1; tie_hits[s] = th; tie_counts[s] = tc
    fp = MorganEncoder().encode_entities(ents).astype(np.float32); fs = fp.sum(1); hm = np.zeros(n, np.uint8); hm_tie = np.zeros(n, np.uint8); morgan_ties = np.zeros(n, np.int32)
    for st in range(0, n, 128):
        inter = fp[qi[st:st+128]] @ fp.T; union = fs[qi[st:st+128], None] + fs[None, :] - inter
        sim = np.divide(inter, union, out=np.zeros_like(inter), where=union > 0); sim[np.arange(len(sim)), qi[st:st+128]] = -1
        t1 = sim.argmax(1); hm[st:st+len(t1)] = [ids[t] in set(m["positives"][qids[st+i]]) for i,t in enumerate(t1)]
        mx = sim.max(1)
        for i in range(len(sim)):
            tied = np.flatnonzero(sim[i] == mx[i]); morgan_ties[st+i] = len(tied); hm_tie[st+i] = any(ids[t] in set(m["positives"][qids[st+i]]) for t in tied)
    H = np.stack([hits[s].astype(np.float32) for s in seeds], 1)
    mean_seed = H.mean(1); diff = mean_seed - hm.astype(np.float32)
    rng = np.random.default_rng(20261224)
    bq = [float(diff[rng.integers(0, n, n)].mean()) for _ in range(1000)]
    sc = v4["scaffold_by_entity"]; scid = np.array([sc[q] for q in qids])
    ug, inv = np.unique(scid, return_inverse=True); cnts = np.bincount(inv); gsum = np.bincount(inv, weights=diff)
    gmean = gsum / cnts
    bsc = []
    for _ in range(1000):
        sel = rng.integers(0, len(ug), len(ug))
        bsc.append(float(np.average(gmean[sel], weights=cnts[sel])))
    out = {"name": "v4-d2-unified-eval-v1", "model": "GINE+SupCon (3 seeds, frozen baseline)",
           "split": "scaffold_split_v4.test valid 8019", "n_queries": n,
           "seed_hit1": {str(s): round(float(hits[s].mean()), 6) for s in seeds},
           "seed_hit1_mean": round(float(mean_seed.mean()), 6), "seed_hit1_sd": round(float(H.mean(0).std(ddof=1)), 6),
           "morgan_hit1": round(float(hm.mean()), 6),
           "paired_diff_mean": round(float(diff.mean()), 6),
           "query_bootstrap_ci95": [round(float(np.quantile(bq, .025)), 6), round(float(np.quantile(bq, .975)), 6)],
           "scaffold_cluster_bootstrap_ci95": [round(float(np.quantile(bsc, .025)), 6), round(float(np.quantile(bsc, .975)), 6)],
           "n_scaffold_groups": int(len(ug)), "bootstrap": {"n_resamples": 1000, "seed": 20261224}}
    Ht = np.stack([tie_hits[s].astype(np.float32) for s in seeds], 1); mean_t = Ht.mean(1); diff_t = mean_t - hm_tie.astype(np.float32)
    rng = np.random.default_rng(20261224); bqt = [float(diff_t[rng.integers(0, n, n)].mean()) for _ in range(1000)]
    gsum_t = np.bincount(inv, weights=diff_t); gmean_t = gsum_t / cnts; bsc_t = []
    for _ in range(1000):
        sel = rng.integers(0, len(ug), len(ug)); bsc_t.append(float(np.average(gmean_t[sel], weights=cnts[sel])))
    out["tie_aware"] = {
        "seed_hit1": {str(s): round(float(tie_hits[s].mean()), 6) for s in seeds},
        "seed_hit1_mean": round(float(mean_t.mean()), 6), "seed_hit1_sd": round(float(Ht.mean(0).std(ddof=1)), 6),
        "morgan_hit1": round(float(hm_tie.mean()), 6), "paired_diff_mean": round(float(diff_t.mean()), 6),
        "query_bootstrap_ci95": [round(float(np.quantile(bqt, .025)), 6), round(float(np.quantile(bqt, .975)), 6)],
        "scaffold_cluster_bootstrap_ci95": [round(float(np.quantile(bsc_t, .025)), 6), round(float(np.quantile(bsc_t, .975)), 6)],
        "n_queries_with_tied_top1": int((morgan_ties > 1).sum()),
        "tie_rule": "hit1=1 if any top-scoring tied candidate is positive; argmax-first used as tie-break variant",
    }
    out["previous_difference"] = "argmax-first test hit1 differs slightly from prior evaluate report (seed43 .87779 vs .877915; Morgan .717671 vs .716798) due to top1 ties; tie-aware values are primary here"
    np.savez("artifacts/v4_d2_per_query_test.npz", query_ids=np.array(qids), seed_hit1=H.astype(np.uint8),
             mean_seed_hit1=mean_seed, morgan_hit1=hm, scaffold=np.array(scid),
             tie_seed_hit1=Ht.astype(np.uint8), tie_mean_seed_hit1=mean_t, morgan_tie_hit1=hm_tie, morgan_tie_counts=morgan_ties,
             **{f"top1_seed{s}": tops[s] for s in seeds})
    Path("reports/v4_d2_unified_eval.json").write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
