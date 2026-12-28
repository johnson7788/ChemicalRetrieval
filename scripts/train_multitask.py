#!/usr/bin/env python3
"""Jointly train similarity ranking, local structure and knowledge association."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from chemretrieval.dataset import Dataset
from chemretrieval.encoders.graph import (
    GraphEncoderConfig,
    MolecularGraphEncoder,
    num_parameters,
)
from chemretrieval.knowledge import KnowledgeStore
from chemretrieval.retrieval import ChemRetrievalEngine
from chemretrieval.training.multitask import (
    MultiTaskChemModel,
    MultiTaskConfig,
    build_multitask_data,
    evaluate_multitask,
    train_multitask,
)
from chemretrieval.training.pretrain import seed_everything


def _similarity_metrics_from_embeddings(
    embeddings: torch.Tensor,
    scaffold_labels: torch.Tensor,
    query_indices: list[int],
) -> dict:
    sim = embeddings @ embeddings.T
    sim = sim.clone()
    sim.fill_diagonal_(float("-inf"))
    order = sim.argsort(dim=-1, descending=True)
    ranks = []
    for i in query_indices:
        rel = scaffold_labels == scaffold_labels[i]
        rel[i] = False
        if not rel.any():
            continue
        row = order[i]
        first = next(j for j, idx in enumerate(row.tolist()) if bool(rel[idx]))
        ranks.append((row, rel, first + 1))
    n = len(ranks)
    rec = {1: [], 5: [], 10: []}
    for row, rel, _ in ranks:
        for k in rec:
            rec[k].append(float(rel[row[:k]].sum().item() / rel.sum().item()))
    return {
        "n_queries": n,
        "recall@1": round(sum(rec[1]) / n, 6) if n else None,
        "recall@5": round(sum(rec[5]) / n, 6) if n else None,
        "recall@10": round(sum(rec[10]) / n, 6) if n else None,
        "mrr": round(sum(1.0 / r for _, _, r in ranks) / n, 6) if n else None,
    }


def _brief_lookup(store: KnowledgeStore, engine: ChemRetrievalEngine, smiles: str):
    result = store.lookup_by_smiles(smiles, engine)
    if not result.get("found"):
        return {"query_smiles": smiles, **result}
    bio = result.get("bioactivity", {})
    lit = result.get("literature", {})
    patents = result.get("patents", {})
    return {
        "query_smiles": smiles,
        "found": True,
        "entity_id": result["entity_id"],
        "name": result["name"],
        "properties": result["properties"],
        "bioactivity": {
            "n_assay_rows": bio.get("n_assay_rows"),
            "outcome_counts": bio.get("outcome_counts"),
            "active_assay_samples": bio.get("active_assay_samples", [])[:2],
        },
        "literature": {
            "n_references": lit.get("n_references"),
            "reference_samples": lit.get("reference_samples", [])[:2],
        },
        "patents": patents,
        "search_text": result["search_text"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/sample"))
    parser.add_argument("--knowledge", type=Path, default=Path("data/sample/knowledge.json"))
    parser.add_argument(
        "--graph-checkpoint",
        type=Path,
        default=Path("artifacts/graph_pretrain/graph.pt"),
    )
    parser.add_argument("--out", type=Path, default=Path("artifacts/multitask"))
    parser.add_argument("--report", type=Path, default=Path("reports/multitask_knowledge.json"))
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    ds = Dataset.load(args.data)
    store = KnowledgeStore.load(args.knowledge)
    splits = json.loads((args.data / "splits.json").read_text(encoding="utf-8"))["entity_split"]
    data = build_multitask_data(ds, store)
    idx_of = {eid: i for i, eid in enumerate(data.entity_ids)}
    split_idx = {
        name: [idx_of[eid] for eid in values] for name, values in splits.items()
    }
    ckpt = torch.load(args.graph_checkpoint, map_location="cpu", weights_only=False)
    graph_config = GraphEncoderConfig(**ckpt["model_config"])
    # Must happen before the task heads (and thus any random initialization)
    # are created: train_multitask() seeding later is too late for model init.
    seed_everything(args.seed)
    graph_encoder = MolecularGraphEncoder(graph_config)
    graph_encoder.load_state_dict(ckpt["state_dict"])
    config = MultiTaskConfig(epochs=args.epochs, seed=args.seed)
    model = MultiTaskChemModel(graph_encoder, config)

    with torch.no_grad():
        model.eval()
        raw_before = model.encode_molecules(data.graph_batch)
        before_all = _similarity_metrics_from_embeddings(
            raw_before, data.scaffold_labels, list(range(len(data.entity_ids)))
        )
        before_val = _similarity_metrics_from_embeddings(
            raw_before, data.scaffold_labels, split_idx["val"]
        )
        before_test = _similarity_metrics_from_embeddings(
            raw_before, data.scaffold_labels, split_idx["test"]
        )

    args.out.mkdir(parents=True, exist_ok=True)
    history = train_multitask(
        model,
        data,
        split_idx["train"],
        config=config,
        checkpoint_path=args.out / "multitask.pt",
    )
    all_metrics = evaluate_multitask(model, data)
    val_metrics = evaluate_multitask(model, data, query_indices=split_idx["val"])
    test_metrics = evaluate_multitask(model, data, query_indices=split_idx["test"])

    engine = ChemRetrievalEngine(ds)
    examples = []
    for name in ("Aspirin", "Caffeine", "D-Glucose"):
        entity = next((e for e in ds.entities if e.name == name), None)
        if entity is not None:
            examples.append(_brief_lookup(store, engine, entity.canonical_smiles))
    lookup_path = args.report.with_name("knowledge_lookup_examples.json")
    lookup_path.write_text(
        json.dumps(examples, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    report = {
        "name": "multitask-knowledge-v1",
        "data": {
            "n_entities": len(data.entity_ids),
            "split_counts": {k: len(v) for k, v in split_idx.items()},
            "knowledge_records": len(store.records),
            "knowledge_text_preview": store.text(data.entity_ids[0])[:500],
        },
        "config": config.to_dict(),
        "graph_config": graph_config.to_dict(),
        "n_parameters": num_parameters(model),
        "history_last": history[-1],
        "results": {
            "all": all_metrics,
            "val": val_metrics,
            "test": test_metrics,
        },
        "before_similarity_raw_graph_encoder": {
            "all": before_all,
            "val": before_val,
            "test": before_test,
        },
        "baseline_fingerprint_similarity_scaffold": {
            "n_queries": 24,
            "recall@1": 0.149306,
            "recall@5": 0.568452,
            "recall@10": 0.726191,
            "mrr": 0.963542,
        },
        "knowledge_lookup_examples": str(lookup_path),
        "checkpoint": str(args.out / "multitask.pt"),
        "notes": [
            "A single shared molecular graph encoder is trained jointly with three task losses.",
            "Train=22 entities; val=3; test=3. All-28 metrics include training entities.",
            "Similarity retrieval uses same-scaffold relevance and masks self.",
            "Knowledge retrieval matches a molecule embedding to 28 knowledge-card text embeddings; the card returns property/activity/literature/patent fields.",
            "Knowledge cards are PubChem PUG-REST assaysummary + PUG-View Literature/Patents snapshots; patents are PUG-View listed identifiers, not a full patent count.",
        ],
    }
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    def short(m: dict) -> str:
        return (
            f"R@1={m['recall@1']:.3f} / R@5={m['recall@5']:.3f} / "
            f"R@10={m['recall@10']:.3f} / MRR={m['mrr']:.3f}"
        )

    lines = [
        "# 多任务联合训练与知识关联",
        "",
        f"共享图编码器（{num_parameters(model):,} 参数），同时训练相似度排序、结构属性识别与分子-知识卡匹配。",
        "",
        "## 测试集结果（3 个留出实体）",
        "",
        f"- 相似度排序（同骨架，self masked）：{short(test_metrics['similarity_retrieval'])}；"
        f"训练前图编码器为 {short(before_test)}。",
        f"- 局部结构属性：功能团 F1={test_metrics['local_structure']['functional_group_f1']:.3f}，"
        f"mae={test_metrics['local_structure']['all_attribute_mae']:.3f}。",
        f"- 分子→知识卡检索：{short(test_metrics['knowledge_retrieval'])}",
        "",
        "完整 all/val/test 指标、before 基线与配置见 `reports/multitask_knowledge.json`。",
        "",
        "## 知识查找示例",
        "",
        "`reports/knowledge_lookup_examples.json` 保存了 Aspirin/Caffeine/D-Glucose 的"
        "SMILES→知识记录：物化性质、BioAssay 活性汇总/样例、文献引用计数/样例与专利标识。",
        "",
        "## 限制",
        "",
        "- 28 个种子实体，val/test 各 3 个；不能据此外推泛化。",
        "- BioAssay 活性来自 assaysummary 行级汇总；专利是 PUG-View 列出的标识，非完整专利计数。",
    ]
    args.report.with_suffix(".md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "test_similarity": test_metrics["similarity_retrieval"],
                "test_local_structure": test_metrics["local_structure"],
                "test_knowledge_retrieval": test_metrics["knowledge_retrieval"],
                "all_similarity": all_metrics["similarity_retrieval"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    print(f"wrote {args.report}")


if __name__ == "__main__":
    main()
