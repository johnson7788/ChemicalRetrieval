#!/usr/bin/env python3
"""Run masked graph pretraining ablations for SMILES and 3D input features."""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from chemretrieval.dataset import Dataset
from chemretrieval.encoders.graph import (
    GraphEncoderConfig,
    GraphFeaturizer,
    MolecularGraphEncoder,
    num_parameters,
)
from chemretrieval.normalize import scaffold_smiles
from chemretrieval.retrieval.metrics import (
    mean_reciprocal_rank,
    recall_at_k,
)
from chemretrieval.training.pretrain import (
    MaskedPretrainConfig,
    embed_graphs,
    pretrain_graph_encoder,
)


def _scaffold(entity) -> str:
    return scaffold_smiles(entity.canonical_smiles) or "__ACYCLIC__"


def evaluate_embedding_retrieval(
    embeddings: torch.Tensor,
    entity_ids: list[str],
    scaffolds: dict[str, str],
    *,
    query_ids: set[str] | None = None,
) -> dict:
    emb = embeddings.detach().cpu().float()
    sim = emb @ emb.T
    sim.fill_diagonal_(float("-inf"))
    order = np.argsort(-sim.numpy(), axis=1)
    rows = []
    for i, qid in enumerate(entity_ids):
        if query_ids is not None and qid not in query_ids:
            continue
        relevant = {
            j_id
            for j_id, s in scaffolds.items()
            if j_id != qid and s == scaffolds[qid]
        }
        if not relevant:
            continue
        ranked = [entity_ids[j] for j in order[i] if entity_ids[j] != qid]
        rows.append(
            {
                "query": qid,
                "n_relevant": len(relevant),
                "recall@1": recall_at_k(ranked, relevant, 1),
                "recall@5": recall_at_k(ranked, relevant, 5),
                "recall@10": recall_at_k(ranked, relevant, 10),
                "mrr": mean_reciprocal_rank(ranked, relevant),
            }
        )
    if not rows:
        return {"n_queries": 0}
    return {
        "n_queries": len(rows),
        "recall@1": round(float(np.mean([r["recall@1"] for r in rows])), 6),
        "recall@5": round(float(np.mean([r["recall@5"] for r in rows])), 6),
        "recall@10": round(float(np.mean([r["recall@10"] for r in rows])), 6),
        "mrr": round(float(np.mean([r["mrr"] for r in rows])), 6),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/sample"))
    parser.add_argument("--out", type=Path, default=Path("artifacts/graph_pretrain"))
    parser.add_argument("--report", type=Path, default=Path("reports/graph_pretrain_ablation.json"))
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    ds = Dataset.load(args.data)
    splits = json.loads((args.data / "splits.json").read_text(encoding="utf-8"))
    train_ids = set(splits["entity_split"]["train"])
    val_test_ids = set(splits["entity_split"]["val"]) | set(splits["entity_split"]["test"])
    scaffolds = {e.entity_id: _scaffold(e) for e in ds.entities}

    featurizer = GraphFeaturizer()
    # Build 3D once; models that ignore geometry simply do not consume coords.
    all_graphs = featurizer.featurize_entities(ds.entities, include_3d=True, seed=args.seed)
    train_graphs = [g for g in all_graphs if g.entity_id in train_ids]
    args.out.mkdir(parents=True, exist_ok=True)
    args.report.parent.mkdir(parents=True, exist_ok=True)

    variants = {
        "graph": (False, False),
        "graph+smiles": (True, False),
        "graph+3d": (False, True),
        "graph+smiles+3d": (True, True),
    }
    results = {}
    for name, (use_smiles, use_3d) in variants.items():
        encoder_config = GraphEncoderConfig(
            hidden_dim=args.hidden_dim,
            num_layers=2,
            dropout=0.1,
            use_smiles=use_smiles,
            smiles_dim=256,
            use_3d=use_3d,
        )
        train_config = MaskedPretrainConfig(
            epochs=args.epochs, batch_size=22, seed=args.seed
        )
        print(f"\n=== pretraining {name} ===")
        model, history = pretrain_graph_encoder(
            train_graphs,
            config=train_config,
            model_config=encoder_config,
            checkpoint_path=args.out / f"{name.replace('+', '_')}.pt",
            history_path=args.out / f"{name.replace('+', '_')}_history.json",
        )
        with torch.no_grad():
            emb = embed_graphs(model, all_graphs)
        all_metrics = evaluate_embedding_retrieval(
            emb, [e.entity_id for e in ds.entities], scaffolds
        )
        held_out_metrics = evaluate_embedding_retrieval(
            emb, [e.entity_id for e in ds.entities], scaffolds, query_ids=val_test_ids
        )
        results[name] = {
            "model_config": encoder_config.to_dict(),
            "num_parameters": num_parameters(model),
            "final_train_loss": history[-1]["loss"],
            "final_atom_masked_accuracy": history[-1]["atom_masked_accuracy"],
            "final_bond_masked_accuracy": history[-1]["bond_masked_accuracy"],
            "retrieval_same_scaffold_all_entities": all_metrics,
            "retrieval_same_scaffold_held_out": held_out_metrics,
            "checkpoint": str(args.out / f"{name.replace('+', '_')}.pt"),
        }
        print(name, json.dumps(all_metrics))

    baseline_path = Path("reports/prototype_benchmark.json")
    baseline = None
    if baseline_path.exists():
        baseline = json.loads(baseline_path.read_text(encoding="utf-8")).get(
            "similarity_scaffold"
        )
    report = {
        "name": "graph-pretrain-ablation-v1",
        "dataset": str(args.data),
        "seed": args.seed,
        "epochs": args.epochs,
        "n_train_graphs": len(train_graphs),
        "n_all_graphs": len(all_graphs),
        "pretrain_objective": {
            "atom_masking_rate": 0.15,
            "bond_masking_rate": 0.15,
            "contrastive": "two dropout views, symmetric InfoNCE",
            "loss_weights": {"atom": 1.0, "bond": 1.0, "contrastive": 0.5},
        },
        "fingerprint_baseline_similarity_scaffold": baseline,
        "variants": results,
        "notes": [
            "Pretraining used only the 22 training-split entities; retrieval evaluation uses the same-scaffold relevance rule from benchmarks/prototype_v1.json.",
            "The seed set is deliberately tiny (28 entities, 24 queries with relevant items), so these numbers validate the ablation pipeline and are NOT a reliable estimate of large-scale benefit.",
            "All variants use the same seed, architecture width, epochs, and objective weights; only the input-feature branch changes.",
        ],
    }
    args.report.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"\nwrote {args.report}")


if __name__ == "__main__":
    main()
