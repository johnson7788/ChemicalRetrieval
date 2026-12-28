#!/usr/bin/env python3
"""Frozen-config test evaluation + paired GINE-minus-Morgan CI for supervised GINE."""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from chemretrieval.encoders.graph import GraphEncoderConfig, GraphFeaturizer, MolecularGraphEncoder
from chemretrieval.fingerprints import MorganEncoder
from chemretrieval.retrieval.metrics import bootstrap_ci
from chemretrieval.schema import MoleculeEntity
from chemretrieval.training.pretrain import embed_graphs

SEEDS = (42, 43, 44)
METRICS = ("hit@1", "hit@5", "hit@10", "mrr@10")


def _per_query(sim_fn, qidx, labels, chunk=256):
    counts = np.bincount(labels, minlength=labels.max() + 1)
    ok = counts[labels[qidx]] - 1 > 0
    queried = qidx[ok]
    nq = len(queried)
    h1 = np.zeros(nq); h5 = np.zeros(nq); h10 = np.zeros(nq); rr = np.zeros(nq)
    for start in range(0, nq, chunk):
        qi = queried[start : start + chunk]
        sim = sim_fn(qi)
        sim[np.arange(len(qi)), qi] = -1.0
        top = np.argpartition(-sim, 9, axis=1)[:, :10]
        s = np.take_along_axis(sim, top, axis=1)
        top = np.take_along_axis(top, np.argsort(-s, axis=1), axis=1)
        rel = labels[top] == labels[qi, None]
        h1[start : start + len(qi)] = rel[:, :1].any(1)
        h5[start : start + len(qi)] = rel[:, :5].any(1)
        h10[start : start + len(qi)] = rel[:, :10].any(1)
        first = np.argmax(rel, 1)
        rr[start : start + len(qi)] = np.where(rel.any(1), 1.0 / (first + 1), 0.0)
    return queried, {"hit@1": h1, "hit@5": h5, "hit@10": h10, "mrr@10": rr}


def _summary(arrays) -> dict:
    return {m: round(float(arrays[m].mean()), 6) for m in METRICS}


def main() -> None:
    t0 = time.time()
    entities = [MoleculeEntity.from_dict(json.loads(l)) for l in Path("data/pubchem_100k/entities.jsonl").open()]
    ids = [e.entity_id for e in entities]
    idx = {e: i for i, e in enumerate(ids)}
    splits = json.loads(Path("data/pubchem_100k/splits.json").read_text())
    sc = splits["scaffold_by_entity"]
    code = {s: i for i, s in enumerate(sorted(set(sc.values())))}
    labels = np.array([code[sc[e]] for e in ids], dtype=np.int32)
    graphs = GraphFeaturizer().featurize_entities(entities)
    fp = MorganEncoder().encode_entities(entities).astype(np.float32)
    fsum = fp.sum(1)

    def morgan_sim(qi):
        inter = fp[qi] @ fp.T
        union = fsum[qi, None] + fsum[None, :] - inter
        return np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)

    report = {
        "name": "scale-gine-supervised-test-v1",
        "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "gate": json.loads(Path("reports/scale_gine_super_gate.json").read_text()),
        "seeds": list(SEEDS),
        "protocols": {},
        "note": "Test was evaluated once after freezing the 5-epoch supervised config on validation.",
    }
    for scope, sk in (("entity_level", "entity_split"), ("scaffold_level", "scaffold_split")):
        qtest = np.array([idx[e] for e in splits[sk]["test"]], dtype=np.int64)
        mq, mm = _per_query(morgan_sim, qtest, labels)
        morgan = _summary(mm)
        per_seed = []
        for seed in SEEDS:
            r = json.loads(Path(f"reports/scale_gine_super_{scope}_seed{seed}.json").read_text())
            ck = torch.load(r["checkpoint"], map_location="cpu", weights_only=False)
            model = MolecularGraphEncoder(GraphEncoderConfig(**ck["model_config"]))
            model.load_state_dict(ck["state_dict"])
            z = embed_graphs(model, graphs, batch_size=512).detach().cpu().numpy().astype(np.float32)
            z = z / np.maximum(np.linalg.norm(z, axis=1, keepdims=True), 1e-12)
            gq, gm = _per_query(lambda qi: z[qi] @ z.T, qtest, labels)
            assert np.array_equal(gq, mq)
            d = {m: gm[m] - mm[m] for m in METRICS}
            per_seed.append({
                "seed": seed,
                "test": _summary(gm),
                "val": r["val"] | {},
                "paired_diff": {m: float(d[m].mean()) for m in METRICS},
                "paired_ci": {m: bootstrap_ci(d[m].tolist(), n_resamples=1000, seed=20261224) for m in METRICS},
                "raw_hit1": gm["hit@1"].tolist(),
                "raw_morgan_hit1": mm["hit@1"].tolist(),
            })
        # query-level paired difference for hit@1: average over the 3 seeds per query,
        # then bootstrap over queries (the other metrics have per-seed CIs above).
        d1 = np.mean([np.array(s["raw_hit1"]) - np.array(s["raw_morgan_hit1"]) for s in per_seed], axis=0)
        mean_ci_hit1 = bootstrap_ci(d1.tolist(), n_resamples=1000, seed=20261224)
        all_seed_above = all(s["test"]["hit@1"] > morgan["hit@1"] for s in per_seed)
        passed = all_seed_above and mean_ci_hit1["ci_low"] > 0
        report["protocols"][scope] = {
            "eligible_query_count": len(mq),
            "morgan": morgan,
            "supervised_mean": {m: round(float(np.mean([s["test"][m] for s in per_seed])), 6) for m in METRICS},
            "supervised_std": {m: round(float(np.std([s["test"][m] for s in per_seed])), 6) for m in METRICS},
            "per_seed": per_seed,
            "paired_diff_mean_hit1_ci": mean_ci_hit1,
            "gate_passed": passed if scope == "scaffold_level" else None,
        }
        print(scope, "morgan", morgan, "sup", report["protocols"][scope]["supervised_mean"], "gate", passed, flush=True)

    Path("reports/scale_gine_super_test.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    lines = ["# Supervised contrastive GINE test (frozen config)", "",
             "| scope | method | Hit@1 | Hit@5 | Hit@10 | MRR@10 |", "| --- | --- | ---: | ---: | ---: | ---: |"]
    for scope in report["protocols"]:
        p = report["protocols"][scope]
        lines.append(f"| {scope} | Morgan | {p['morgan']['hit@1']:.4f} | {p['morgan']['hit@5']:.4f} | {p['morgan']['hit@10']:.4f} | {p['morgan']['mrr@10']:.4f} |")
        lines.append(f"| {scope} | GINE+SupCon (3 seed mean) | {p['supervised_mean']['hit@1']:.4f} | {p['supervised_mean']['hit@5']:.4f} | {p['supervised_mean']['hit@10']:.4f} | {p['supervised_mean']['mrr@10']:.4f} |")
    Path("reports/scale_gine_super_test.md").write_text("\n".join(lines) + "\n")
    print("wrote reports/scale_gine_super_test.json")


if __name__ == "__main__":
    main()
