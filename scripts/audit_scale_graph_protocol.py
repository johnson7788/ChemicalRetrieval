#!/usr/bin/env python3
"""Audit the 100k graph-pretraining protocol and paired GINE-vs-Morgan differences."""

from __future__ import annotations

import hashlib
import json
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from rdkit import RDLogger

from chemretrieval.encoders.graph import GraphFeaturizer
from chemretrieval.fingerprints import MorganEncoder
from chemretrieval.retrieval.metrics import bootstrap_ci
from chemretrieval.schema import MoleculeEntity
from chemretrieval.training.pretrain import embed_graphs, load_graph_checkpoint

RDLogger.DisableLog("rdApp.*")
ROOT = Path("data/pubchem_100k")


def _ids_hash(ids) -> str:
    return hashlib.sha256(json.dumps(sorted(ids)).encode()).hexdigest()[:16]


def _per_query(sim_fn, qidx, labels, chunk=256):
    """Return per-query metrics (arrays) for eligible queries; sim_fn returns matrix."""

    counts = np.bincount(labels, minlength=labels.max() + 1)
    eligible = counts[labels[qidx]] - 1 > 0
    queried = qidx[eligible]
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


def main() -> None:
    t0 = time.time()
    entities = [MoleculeEntity.from_dict(json.loads(l)) for l in (ROOT / "entities.jsonl").open()]
    ids = [e.entity_id for e in entities]
    idx = {e: i for i, e in enumerate(ids)}
    splits = json.loads((ROOT / "splits.json").read_text())
    sc = splits["scaffold_by_entity"]
    codes_s = {s: i for i, s in enumerate(sorted(set(sc.values())))}
    labels = np.array([codes_s[sc[e]] for e in ids], dtype=np.int32)
    morgan = MorganEncoder().encode_entities(entities).astype(np.float32)
    fsum = morgan.sum(1)

    def morgan_sim(qi):
        inter = morgan[qi] @ morgan.T
        union = fsum[qi, None] + fsum[None, :] - inter
        return np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)

    graphs = GraphFeaturizer().featurize_entities(entities)
    print("graphs ready", round(time.time() - t0, 1), flush=True)

    audit = {
        "name": "scale-graph-protocol-audit-v1",
        "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "dataset": {"n_entities": len(entities), "candidate_gallery": "all 100,000 structures; query removed"},
        "splits": {},
        "leakage": {},
        "seeds": [42, 43, 44],
        "same_queries": {},
        "paired_difference": {},
        "val_baseline": {},
    }
    for key in ("entity_split", "scaffold_split"):
        sp = splits[key]
        audit["splits"][key] = {
            part: {"n": len(sp[part]), "ids_sha256_16": _ids_hash(sp[part])}
            for part in ("train", "val", "test")
        }

    # ---- leakage / duplicate audit -------------------------------------------
    blocks = defaultdict(set)
    for e in entities:
        blocks[e.inchi_key.split("-")[0]].add(e.entity_id)
    stereo = {k: v for k, v in blocks.items() if len(v) > 1}
    leak = {"n_connectivity_blocks_with_stereo_or_duplicate": len(stereo),
            "n_entities_in_those_blocks": sum(len(v) for v in stereo.values())}
    for name, split_key in (("entity_level", "entity_split"), ("scaffold_level", "scaffold_split")):
        pos = {e: i for i, e in enumerate(ids)}
        split_of = {}
        for part in ("train", "val", "test"):
            for e in splits[split_key][part]:
                split_of[e] = part
        cross_blocks = 0
        cross_stereo = 0
        for k, mem in blocks.items():
            parts = {split_of[e] for e in mem}
            if len(parts) > 1:
                cross_blocks += 1
                if len(mem) > 1:
                    cross_stereo += 1
        leak[name] = {
            "connectivity_blocks_cross_split": cross_blocks,
            "stereo_multi_blocks_cross_split": cross_stereo,
            "scaffold_leaks_train_test": len(
                set(sc[e] for e in splits[split_key]["train"])
                & set(sc[e] for e in splits[split_key]["test"])
            ),
        }
    audit["leakage"] = {
        "unique_entity_id": len(set(ids)),
        "unique_inchikey": len({e.inchi_key for e in entities}),
        "unique_canonical_smiles": len({e.canonical_smiles for e in entities}),
        "any_dot_disconnected": sum("." in e.canonical_smiles for e in entities),
        "definition": "connectivity block = first InChIKey block; cross-split means one molecule appears in >1 split",
        **leak,
    }
    print("leak checks", audit["leakage"], flush=True)

    # ---- near duplicate Morgan check for scaffold test -> train ------------
    train_idx = np.array([idx[e] for e in splits["scaffold_split"]["train"]])
    test_idx = np.array([idx[e] for e in splits["scaffold_split"]["test"]])
    max_train = np.zeros(len(test_idx), dtype=np.float32)
    for st in range(0, len(test_idx), 128):
        qi = test_idx[st : st + 128]
        inter = morgan[qi] @ morgan[train_idx].T
        union = fsum[qi, None] + fsum[train_idx][None, :] - inter
        sim = np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)
        max_train[st : st + 128] = sim.max(1)
    audit["leakage"]["scaffold_test_to_train_morgan_top1"] = {
        "n": len(test_idx), "median": float(np.median(max_train)),
        "p90": float(np.quantile(max_train, .9)), "max": float(max_train.max()),
        "n_ge_0.9": int((max_train >= .9).sum()), "n_ge_0.8": int((max_train >= .8).sum()),
        "n_ge_0.7": int((max_train >= .7).sum()),
    }

    # ---- per-query baselines and GINE checkpoints ----------------------------
    report_g = json.loads(Path("reports/scale_graph_pretrain.json").read_text())
    report_f = json.loads(Path("reports/scale_fingerprint_baseline.json").read_text())
    for scope, sk in (("entity_level", "entity_split"), ("scaffold_level", "scaffold_split")):
        qtest = np.array([idx[e] for e in splits[sk]["test"]])
        qval = np.array([idx[e] for e in splits[sk]["val"]])
        mq, mm = _per_query(morgan_sim, qtest, labels)
        mq_v, mm_v = _per_query(morgan_sim, qval, labels)
        audit["same_queries"][scope] = {
            "morgan_eligible_query_count": len(mq),
            "morgan_eligible_sha16": _ids_hash(ids[i] for i in mq),
            "gine_eligible_query_count": report_g["protocols"][scope]["runs"][0]["eval"]["eligible_query_count"],
        }
        assert len(mq) == report_f["results"][scope]["eligible_query_count"]
        audit["val_baseline"][scope] = {
            "method": "morgan 2048 radius2", "eligible": len(mq_v),
            "hit@1": round(float(mm_v["hit@1"].mean()), 6),
            "hit@5": round(float(mm_v["hit@5"].mean()), 6),
            "hit@10": round(float(mm_v["hit@10"].mean()), 6),
            "mrr@10": round(float(mm_v["mrr@10"].mean()), 6),
        }
        diffs = {m: [] for m in ("hit@1", "hit@5", "hit@10", "mrr@10")}
        for seed in (42, 43, 44):
            model = load_graph_checkpoint(f"artifacts/scale_graph/{scope}_seed{seed}.pt")
            z = embed_graphs(model, graphs, batch_size=512).detach().cpu().numpy().astype(np.float32)
            z = z / np.maximum(np.linalg.norm(z, axis=1, keepdims=True), 1e-12)
            gq, gm = _per_query(lambda qi: z[qi] @ z.T, qtest, labels)
            assert np.array_equal(gq, mq)
            for m in diffs:
                d = gm[m] - mm[m]
                diffs[m].append({
                    "seed": seed, "mean_diff": round(float(d.mean()), 6),
                    **bootstrap_ci(d.tolist(), n_resamples=1000, seed=20261224),
                })
        audit["paired_difference"][scope] = diffs
        print("audit", scope, "diff hit1", [x["mean_diff"] for x in diffs["hit@1"]], flush=True)

    Path("reports/scale_graph_protocol_audit.json").write_text(
        json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print("wrote audit in", round(time.time() - t0, 1), "s")


if __name__ == "__main__":
    main()
