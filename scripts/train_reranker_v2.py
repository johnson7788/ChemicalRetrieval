#!/usr/bin/env python3
"""Protocol-isolated reranking evaluation: query / entity / scaffold holdout."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from chemretrieval.dataset import Dataset
from chemretrieval.encoders.graph import GraphFeaturizer
from chemretrieval.fingerprints import MorganEncoder, tanimoto_matrix
from chemretrieval.normalize import scaffold_smiles
from chemretrieval.training.alignment import (
    build_alignment_data,
    embed_alignment_modalities,
    load_alignment_checkpoint,
)
from chemretrieval.training.pretrain import embed_graphs, load_graph_checkpoint
from chemretrieval.training.reranker import RerankConfig, ranking_metrics, train_scorer
from chemretrieval.training.structure_constraints import structural_attribute_targets

SEEDS = (42, 43, 44)
K_POOL = 20


def _cosine_matrix(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    n = np.linalg.norm(x, axis=1, keepdims=True)
    n[n == 0] = 1.0
    return (x / n) @ (x / n).T


def _avg(values):
    vals = [float(v) for v in values if v is not None]
    return round(float(np.mean(vals)), 6) if vals else None


def _mean_metric_rows(rows, split):
    keys = ("top1_accuracy", "recall@1", "recall@5", "recall@10", "mrr")
    return {
        k: _avg([r[split][k] for r in rows]) for k in keys
    } | {"n_queries": rows[0][split]["n_queries"]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/sample"))
    parser.add_argument("--out", type=Path, default=Path("artifacts/reranker_v2"))
    parser.add_argument("--report", type=Path, default=Path("reports/reranker_comparison_v2.json"))
    parser.add_argument("--md", type=Path, default=Path("reports/reranker_comparison_v2.md"))
    parser.add_argument("--epochs", type=int, default=300)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    ds = Dataset.load(args.data)
    splits_payload = json.loads((args.data / "splits.json").read_text(encoding="utf-8"))
    ids = [e.entity_id for e in ds.entities]
    idx_of = {eid: i for i, eid in enumerate(ids)}
    scaffolds = {
        e.entity_id: (scaffold_smiles(e.canonical_smiles) or "__ACYCLIC__")
        for e in ds.entities
    }
    morgan = MorganEncoder().encode_entities(ds.entities)
    tani = np.stack([tanimoto_matrix(morgan[i], morgan) for i in range(len(ids))])
    mw = np.array([e.molecular_weight or 0.0 for e in ds.entities], dtype=np.float32)
    mw_diff = np.abs(mw[:, None] - mw[None, :]) / max(1.0, float(mw.max() - mw.min()))
    xlogps = np.array(
        [e.properties.get("XLogP", np.nan) for e in ds.entities], dtype=np.float32
    )
    xlogps[np.isnan(xlogps)] = float(np.nanmedian(xlogps))
    xlogp_diff = np.clip(np.abs(xlogps[:, None] - xlogps[None, :]) / 5.0, 0, None)

    graphs = GraphFeaturizer().featurize_entities(ds.entities)
    attr_cos = _cosine_matrix(
        structural_attribute_targets(
            build_alignment_data(ds, args.data, ids, scaffold_vocab={}).graphs
        ).numpy()
    )
    # Features from models trained on the matching split only.
    entity_graph = load_graph_checkpoint("artifacts/graph_pretrain/graph.pt")
    entity_align_model, entity_payload = load_alignment_checkpoint(
        "artifacts/alignment/whole_molecule_only.pt"
    )
    entity_align_data = build_alignment_data(
        ds, args.data, ids, scaffold_vocab=entity_payload.get("scaffold_vocab", {})
    )
    entity_graph_cos = _cosine_matrix(
        embed_graphs(entity_graph, graphs).detach().cpu().numpy()
    )
    entity_align_cos = _cosine_matrix(
        embed_alignment_modalities(entity_align_model, entity_align_data)["structure"]
        .detach()
        .cpu()
        .numpy()
    )
    scaf_graph = load_graph_checkpoint("artifacts/scaffold_holdout/graph.pt")
    scaf_align_model, scaf_payload = load_alignment_checkpoint(
        "artifacts/scaffold_holdout/alignment.pt"
    )
    scaf_align_data = build_alignment_data(
        ds, args.data, ids, scaffold_vocab=scaf_payload.get("scaffold_vocab", {})
    )
    scaf_graph_cos = _cosine_matrix(
        embed_graphs(scaf_graph, graphs).detach().cpu().numpy()
    )
    scaf_align_cos = _cosine_matrix(
        embed_alignment_modalities(scaf_align_model, scaf_align_data)["structure"]
        .detach()
        .cpu()
        .numpy()
    )
    feature_names = [
        "tanimoto",
        "graph_cosine",
        "alignment_structure_cosine",
        "attribute_cosine",
        "mw_diff_scaled",
        "xlogp_diff_scaled",
    ]

    def build_rows(query_indices, allowed_train_indices, k, graph_cos, align_cos):
        """Build fixed top-k candidate pools for a protocol.

        Training queries only draw candidates from allowed_train_indices.
        Evaluation queries draw from all 28 (the held-out query itself removed).
        """

        features, labels, baseline_scores = [], [], []
        kept_queries = []
        for i in query_indices:
            universe = (
                allowed_train_indices
                if i in set(allowed_train_indices)
                else list(range(len(ids)))
            )
            candidates = [
                j for j in np.argsort(-tani[i], kind="stable")
                if j != i and j in universe
            ][:k]
            rel = np.array(
                [scaffolds[ids[j]] == scaffolds[ids[i]] for j in candidates]
            )
            if not rel.any():
                continue
            feats = np.array(
                [
                    [
                        tani[i, j],
                        graph_cos[i, j],
                        align_cos[i, j],
                        attr_cos[i, j],
                        mw_diff[i, j],
                        xlogp_diff[i, j],
                    ]
                    for j in candidates
                ],
                dtype=np.float32,
            )
            features.append(feats)
            labels.append(rel)
            baseline_scores.append(tani[i, candidates])
            kept_queries.append(i)
        return (
            torch.from_numpy(np.stack(features)),
            torch.from_numpy(np.stack(labels)),
            np.stack(baseline_scores),
            kept_queries,
        )

    def evaluate_protocol(name, split, train_universe_mode, graph_cos, align_cos):
        train_ids = [idx_of[eid] for eid in split["train"]]
        if train_universe_mode == "train_only":
            allowed_train = train_ids
        elif train_universe_mode == "all":
            allowed_train = list(range(len(ids)))
        else:
            raise ValueError(train_universe_mode)
        k = min(K_POOL, len(allowed_train) - 1)
        Xtr, ytr, btr, qtr = build_rows(train_ids, allowed_train, k, graph_cos, align_cos)
        Xva, yva, bva, qva = build_rows(
            [idx_of[eid] for eid in split["val"]], allowed_train, k, graph_cos, align_cos
        )
        Xte, yte, bte, qte = build_rows(
            [idx_of[eid] for eid in split["test"]], allowed_train, k, graph_cos, align_cos
        )
        if Xtr.shape[0] == 0 or Xte.shape[0] == 0:
            raise ValueError(f"empty protocol split: {name}")

        # z-score on training pairs only
        flat = Xtr.reshape(-1, Xtr.shape[-1])
        mu = flat.mean(0, keepdims=True)
        sd = flat.std(0, keepdims=True)
        sd[sd < 1e-6] = 1.0
        Xtr_n = (Xtr - mu) / sd
        Xva_n = (Xva - mu) / sd
        Xte_n = (Xte - mu) / sd

        def m(scores, labels):
            return ranking_metrics(scores, labels)

        result = {
            "definition": {
                "train_query_split": "train",
                "train_candidate_universe": train_universe_mode,
                "eval_candidate_universe": "all entities (self excluded)",
                "candidate_pool_k": k,
                "same_scaffold_relevance": True,
                "note": "test/scaffold entities are excluded from training when universe=train_only",
            },
            "queries": {
                "train": [ids[i] for i in qtr],
                "val": [ids[i] for i in qva],
                "test": [ids[i] for i in qte],
            },
            "n_queries": {"train": len(qtr), "val": len(qva), "test": len(qte)},
            "pool_positive_counts": {
                "train": int(ytr.sum().item()),
                "val": int(yva.sum().item()),
                "test": int(yte.sum().item()),
            },
            "baseline_fingerprint": {
                "train": m(torch.from_numpy(btr), ytr),
                "val": m(torch.from_numpy(bva), yva),
                "test": m(torch.from_numpy(bte), yte),
            },
        }
        methods = {}
        for method in ("triplet", "listwise"):
            runs = []
            for seed in SEEDS:
                cfg = RerankConfig(loss=method, epochs=args.epochs, seed=seed)
                model, history = train_scorer(Xtr_n, ytr, config=cfg)
                model.eval()
                with torch.no_grad():
                    sva = model(Xva_n)
                    ste = model(Xte_n)
                    str_ = model(Xtr_n)
                run = {
                    "seed": seed,
                    "final_loss": history[-1],
                    "train": m(str_, ytr),
                    "val": m(sva, yva),
                    "test": m(ste, yte),
                }
                runs.append(run)
                if seed == SEEDS[0]:
                    p = args.out / f"{name}_{method}.pt"
                    torch.save(
                        {
                            "protocol": name,
                            "method": method,
                            "config": cfg.to_dict(),
                            "state_dict": model.state_dict(),
                            "feature_names": feature_names,
                            "feature_mu": mu.tolist(),
                            "feature_sd": sd.tolist(),
                            "training_query_ids": [ids[i] for i in qtr],
                            "train_candidate_universe": train_universe_mode,
                        },
                        p,
                    )
            methods[method] = {
                "runs": runs,
                "mean_seed": {
                    "train": _mean_metric_rows(runs, "train"),
                    "val": _mean_metric_rows(runs, "val"),
                    "test": _mean_metric_rows(runs, "test"),
                },
            }
        result["methods"] = methods
        return result

    protocols = {
        "query_level_leave_out": evaluate_protocol(
            "query_level_leave_out",
            splits_payload["entity_split"],
            "all",
            entity_graph_cos,
            entity_align_cos,
        ),
        "entity_level_holdout": evaluate_protocol(
            "entity_level_holdout",
            splits_payload["entity_split"],
            "train_only",
            entity_graph_cos,
            entity_align_cos,
        ),
        "scaffold_level_holdout": evaluate_protocol(
            "scaffold_level_holdout",
            splits_payload["scaffold_split"],
            "train_only",
            scaf_graph_cos,
            scaf_align_cos,
        ),
    }
    report = {
        "name": "reranker-comparison-v2",
        "epochs": args.epochs,
        "seeds": list(SEEDS),
        "protocols": protocols,
        "feature_names": feature_names,
        "notes": [
            "query_level_leave_out: same as v1 legacy protocol; test entities appear as candidate negatives during training. Valid only as query-disjoint evaluation.",
            "entity_level_holdout: training candidate pools only use entity_split.train entities; val/test entities never appear in training.",
            "scaffold_level_holdout: training uses scaffold_split.train only, with graph/alignment features from scaffold_holdout model trained on the same split; test scaffold is unseen.",
            "Eval candidate universes are all 28 entities (self excluded); same-scaffold relevance.",
            "v1 report artifacts/reranker was deprecated because its candidate pool was not entity-disjoint.",
        ],
    }
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    lines = [
        "# Triplet vs Listwise 重排（v2，协议隔离）",
        "",
        "v1 的候选池包含了全部验证/测试实体，已废弃；v2 区分三种留出协议。",
        "",
        "| 协议 | test 查询 | before Top-1 | before R@5 | triplet Top-1/R@5 | listwise Top-1/R@5 |",
        "| --- | ---: | ---: | ---: | ---:| ---: |",
    ]
    for name, p in protocols.items():
        b = p["baseline_fingerprint"]["test"]
        t = p["methods"]["triplet"]["mean_seed"]["test"]
        l = p["methods"]["listwise"]["mean_seed"]["test"]
        lines.append(
            f"| {name} | {p['n_queries']['test']} | {b['top1_accuracy']:.3f} | {b['recall@5']:.3f} | "
            f"{t['top1_accuracy']:.3f}/{t['recall@5']:.3f} | {l['top1_accuracy']:.3f}/{l['recall@5']:.3f} |"
        )
    lines += [
        "",
        "完整 val/test 指标与每 seed 明细见 `reports/reranker_comparison_v2.json`。",
        "entity-level 与 scaffold-level 才可用于声称新分子/新骨架留出；query-level 只允许用于查询留出。",
        "所有结果仍是 3–5 条查询的小样本。",
        "",
    ]
    args.md.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
