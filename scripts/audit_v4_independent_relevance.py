#!/usr/bin/env python3
"""C3: audit independent assay labels and build a weak active-assay-link diagnostic."""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from chemretrieval.fingerprints import MorganEncoder
from chemretrieval.schema import MoleculeEntity


def _norm(a):
    a = a.astype(np.float32)
    return a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-12)


def _eval(sim, qidx, pos):
    sim = sim.copy(); sim[np.arange(len(qidx)), qidx] = -1
    top = np.argpartition(-sim, 9, axis=1)[:, :10]
    top = np.take_along_axis(top, np.argsort(-np.take_along_axis(sim, top, 1), 1), 1)
    h = {k: np.zeros(len(qidx), np.float32) for k in (1, 5, 10)}; rr = np.zeros(len(qidx), np.float32)
    for i in range(len(qidx)):
        rel = np.array([t in pos[i] for t in top[i]])
        for k in (1, 5, 10): h[k][i] = rel[:k].any()
        rr[i] = 1 / (np.argmax(rel) + 1) if rel.any() else 0
    return {"n": len(qidx), "hit@1": round(float(h[1].mean()), 4), "hit@5": round(float(h[5].mean()), 4),
            "hit@10": round(float(h[10].mean()), 4), "mrr@10": round(float(rr.mean()), 4),
            "mean_positives": round(float(np.mean([len(pos[i]) for i in range(len(qidx))])), 2)}


def main() -> None:
    ents = [MoleculeEntity.from_dict(json.loads(l)) for l in Path("data/pubchem_100k/entities.jsonl").open()]
    ids = [e.entity_id for e in ents]; idx = {e: i for i, e in enumerate(ids)}
    v4 = json.loads(Path("data/pubchem_100k/splits_v4.json").read_text())["scaffold_split_v4"]
    rich = json.loads(Path("data/pubchem_100k/knowledge_10k_rich.json").read_text())["records"]
    by_aid = defaultdict(set); outcome = Counter(); active_mols = set()
    for e, d in rich.items():
        b = d.get("bioactivity", {})
        outcome.update(b.get("outcome_counts", {}))
        for a in b.get("active_assay_samples", []):
            by_aid[a["aid"]].add(e); active_mols.add(e)
    active = sorted(active_mols); amap = {e: i for i, e in enumerate(active)}
    links = sorted({e for e in active if e in set(v4["val"])})
    pos = {}
    for q in links:
        aset = [a["aid"] for a in rich[q]["bioactivity"]["active_assay_samples"]]
        p = set().union(*(by_aid[a] for a in aset)) - {q}
        if p: pos[q] = p
    audit = {
        "name": "v4-independent-relevance-audit-v1", "rich_records": len(rich),
        "n_with_assay_rows": sum(d.get("bioactivity", {}).get("n_assay_rows", 0) > 0 for d in rich.values()),
        "n_with_active_samples": len(active_mols), "n_active_assay_samples": sum(len(d["bioactivity"].get("active_assay_samples", [])) for d in rich.values()),
        "n_unique_aids": len(by_aid), "n_aids_with_ge2_active": sum(len(v) >= 2 for v in by_aid.values()),
        "n_active_link_pairs": sum(len(v)*(len(v)-1)//2 for v in by_aid.values()),
        "outcome_count_totals": dict(outcome),
        "val_active_queries": len(links), "val_usable_queries": len(pos),
        "availability_gap": "no per-molecule per-assay outcome table: outcome_counts are aggregate; active_assay_samples only lists active rows (aid,assay_name); no inactive labels per assay, no assay summary structure for inactive",
        "conclusion": "cannot construct a full independent gold retrieval benchmark from local summaries; recorded gap; weak same-active-assay link diagnostic only",
    }
    Path("reports/v4_independent_relevance_audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n")
    qidx = np.array([amap[e] for e in pos]); posmap = {i: {amap[e] for e in pos[q]} for i, q in enumerate(pos)}
    zs = _norm(np.load(".data_cache/v4_gine_super_seed42_emb.npy").astype(np.float32))
    zb = _norm(np.load(".data_cache/v4_b3_finetune_emb.npy").astype(np.float32))
    fp = MorganEncoder().encode_entities(ents).astype(np.float32); fs = fp.sum(1)
    inter = fp[[idx[e] for e in pos]] @ fp[[idx[e] for e in active]].T
    union = fs[[idx[e] for e in pos]][:, None] + fs[[idx[e] for e in active]][None, :] - inter
    simfp = np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)
    fp_n = _norm(simfp)
    ev = {}
    for name, zz in (("gine_sup", zs), ("b3_finetune", zb)):
        sim = zz[[idx[e] for e in pos]] @ zz[[idx[e] for e in active]].T
        ev[name] = _eval(sim, qidx, posmap)
    ev["morgan"] = _eval(simfp, qidx, posmap)
    Path("reports/v4_independent_relevance_eval.json").write_text(json.dumps({"name":"v4-weak-active-assay-link-val-v1","queries":len(pos),
        "candidate_pool":"5005 active-rich entities; positive = shares >=1 active assay; self excluded","metrics":ev,
        "caveat":"weak active-only link diagnostic, not a complete activity-retrieval benchmark"}, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(audit, ensure_ascii=False, indent=2)); print(json.dumps(ev, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
