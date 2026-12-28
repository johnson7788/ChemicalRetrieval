#!/usr/bin/env python3
"""100k-scale GINE masked pretraining and same-scaffold retrieval evaluation."""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from rdkit import RDLogger

from chemretrieval.encoders.graph import GraphEncoderConfig, GraphFeaturizer
from chemretrieval.retrieval.metrics import bootstrap_ci
from chemretrieval.schema import MoleculeEntity
from chemretrieval.training.pretrain import (
    MaskedPretrainConfig,
    embed_graphs,
    pretrain_graph_encoder,
)

RDLogger.DisableLog("rdApp.*")


def evaluate_embedding_split(
    name: str,
    qidx: np.ndarray,
    label_codes: np.ndarray,
    X: np.ndarray,
    *,
    top_k: int = 10,
    chunk: int = 256,
) -> dict:
    X = np.asarray(X, dtype=np.float32)
    X = X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)
    full_counts = np.bincount(label_codes, minlength=label_codes.max() + 1)
    rel_count = full_counts[label_codes[qidx]] - 1
    eligible_mask = rel_count > 0
    query_indices = qidx[eligible_mask]
    nq = len(query_indices)
    hits = {k: np.zeros(nq, dtype=np.float32) for k in (1, 5, 10)}
    rr10 = np.zeros(nq, dtype=np.float32)
    relevant_total = int(rel_count[eligible_mask].sum())
    relevant_in_top10 = 0
    started = time.time()
    for start in range(0, nq, chunk):
        qi = query_indices[start : start + chunk]
        sim = X[qi] @ X.T
        sim[np.arange(len(qi)), qi] = -1.0
        top = np.argpartition(-sim, top_k - 1, axis=1)[:, :top_k]
        top_scores = np.take_along_axis(sim, top, axis=1)
        top = np.take_along_axis(top, np.argsort(-top_scores, axis=1), axis=1)
        rel = label_codes[top] == label_codes[qi, None]
        for k in (1, 5, 10):
            hits[k][start : start + len(qi)] = rel[:, :k].any(axis=1)
        first = np.argmax(rel, axis=1)
        got = rel.any(axis=1)
        rr10[start : start + len(qi)] = np.where(got, 1.0 / (first + 1), 0.0)
        relevant_in_top10 += int(rel.sum())
    out = {
        "split": name,
        "query_count": int(len(qidx)),
        "eligible_query_count": int(eligible_mask.sum()),
        "excluded_no_same_scaffold_candidate": int((~eligible_mask).sum()),
        "n_relevant_total": relevant_total,
        "mean_relevant_per_query": round(relevant_total / nq, 3),
        "candidate_gallery_size": len(X),
        "labels": "same Bemis-Murcko scaffold; query itself excluded",
        "hit@1": round(float(hits[1].mean()), 6),
        "hit@5": round(float(hits[5].mean()), 6),
        "hit@10": round(float(hits[10].mean()), 6),
        "mrr@10": round(float(rr10.mean()), 6),
        "micro_recall@10": round(relevant_in_top10 / max(1, relevant_total), 8),
        "bootstrap_ci_95": {
            "hit@1": bootstrap_ci(hits[1].tolist(), n_resamples=1000, seed=20261224),
            "hit@5": bootstrap_ci(hits[5].tolist(), n_resamples=1000, seed=20261224),
            "hit@10": bootstrap_ci(hits[10].tolist(), n_resamples=1000, seed=20261224),
            "mrr@10": bootstrap_ci(rr10.tolist(), n_resamples=1000, seed=20261224),
        },
    }
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--seeds", default="42")
    parser.add_argument("--scopes", default="entity_level,scaffold_level")
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--out", type=Path, default=Path("artifacts/scale_graph"))
    parser.add_argument("--report", type=Path, default=Path("reports/scale_graph_pretrain.json"))
    parser.add_argument("--md", type=Path, default=Path("reports/scale_graph_pretrain.md"))
    args = parser.parse_args()
    seeds = [int(x) for x in args.seeds.split(",") if x.strip()]
    scopes = [x for x in args.scopes.split(",") if x.strip()]
    args.out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    entities = [
        MoleculeEntity.from_dict(json.loads(line))
        for line in Path("data/pubchem_100k/entities.jsonl").open(encoding="utf-8")
    ]
    ids = [e.entity_id for e in entities]
    idx = {eid: i for i, eid in enumerate(ids)}
    print(f"loaded {len(ids)} entities in {round(time.time()-t0,1)}s", flush=True)
    t1 = time.time()
    graphs = GraphFeaturizer().featurize_entities(entities)
    print(f"featurized 100k graphs in {round(time.time()-t1,1)}s", flush=True)
    splits = json.loads(Path("data/pubchem_100k/splits.json").read_text())
    sc = splits["scaffold_by_entity"]
    code = {s: i for i, s in enumerate(sorted(set(sc.values())))}
    label_codes = np.array([code[sc[e]] for e in ids], dtype=np.int32)
    # same eligible sets as reports/scale_fingerprint_baseline.json
    fingerprint = json.loads(Path("reports/scale_fingerprint_baseline.json").read_text())["results"]

    report = {
        "name": "chemretrieval-scale-graph-pretrain-v1",
        "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "epochs": args.epochs,
        "seeds": seeds,
        "training": "Masked atom/bond reconstruction (15% each) + dropout-view InfoNCE, from scratch per split",
        "batch_size": args.batch_size,
        "protocols": {},
        "fingerprint_baseline": {
            k: {m: fingerprint[k][m] for m in ("eligible_query_count", "hit@1", "hit@5", "hit@10", "mrr@10")}
            for k in fingerprint
        },
    }
    for scope in scopes:
        split_key = "entity_split" if scope == "entity_level" else "scaffold_split"
        sp = splits[split_key]
        train_idx = np.array([idx[e] for e in sp["train"]], dtype=np.int64)
        test_idx = np.array([idx[e] for e in sp["test"]], dtype=np.int64)
        train_graphs = [graphs[i] for i in train_idx]
        runs = []
        for seed in seeds:
            cfg = MaskedPretrainConfig(
                epochs=args.epochs,
                batch_size=args.batch_size,
                lr=1e-3,
                weight_decay=1e-4,
                seed=seed,
                device="cpu",
            )
            ck = args.out / f"{scope}_seed{seed}.pt"
            hp = args.out / f"{scope}_seed{seed}_history.json"
            seed_start = time.time()
            model, history = pretrain_graph_encoder(
                train_graphs,
                config=cfg,
                checkpoint_path=ck,
                history_path=hp,
                verbose=False,
            )
            print(
                f"[{scope} seed={seed}] train {round(time.time()-seed_start,1)}s "
                f"final loss={history[-1]['loss']:.4f}",
                flush=True,
            )
            z = embed_graphs(model, graphs, batch_size=512).detach().cpu().numpy()
            ev = evaluate_embedding_split(scope, test_idx, label_codes, z)
            runs.append(
                {
                    "seed": seed,
                    "checkpoint": str(ck),
                    "train_seconds": round(time.time() - seed_start, 1),
                    "final_loss": history[-1]["loss"],
                    "final_metrics": history[-1],
                    "eval": ev,
                }
            )
            print(
                f"[{scope} seed={seed}] eval hit@1={ev['hit@1']:.3f} hit@10={ev['hit@10']:.3f} "
                f"mrr@10={ev['mrr@10']:.3f}",
                flush=True,
            )
        keys = ("hit@1", "hit@5", "hit@10", "mrr@10", "micro_recall@10")
        report["protocols"][scope] = {
            "n_train_graphs": len(train_idx),
            "n_test_entities": len(test_idx),
            "mean_std": {
                k: [round(float(np.mean([r["eval"][k] for r in runs])), 6),
                    round(float(np.std([r["eval"][k] for r in runs])), 6)]
                for k in keys
            },
            "runs": runs,
        }
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    lines = [
        "# 100k GINE 掩码预训练（scale graph validation）",
        "",
        f"epochs={args.epochs}, batch={args.batch_size}, seeds={seeds}; 每 scope 只用其 split train，GINE 从零训练。",
        "",
        "| scope | seed | Hit@1 | Hit@5 | Hit@10 | MRR@10 |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for scope, p in report["protocols"].items():
        for r in p["runs"]:
            e = r["eval"]
            lines.append(
                f"| {scope} | {r['seed']} | {e['hit@1']:.3f} | {e['hit@5']:.3f} | {e['hit@10']:.3f} | {e['mrr@10']:.3f} |"
            )
    lines += ["", "指纹基线（同 eligible 查询）见 reports/scale_fingerprint_baseline.json。", ""]
    args.md.write_text("\n".join(lines), encoding="utf-8")
    print("wrote", args.report)


if __name__ == "__main__":
    main()
