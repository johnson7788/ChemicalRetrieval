#!/usr/bin/env python3
"""Build FAISS semantic indexes from the aligned model and verify end-to-end."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from chemretrieval.dataset import Dataset
from chemretrieval.retrieval import VectorIndex
from chemretrieval.training.alignment import (
    build_alignment_data,
    embed_alignment_modalities,
    load_alignment_checkpoint,
)


def _metrics_from_rankings(ranks: list[int]) -> dict:
    n = len(ranks)
    return {
        "n_queries": n,
        "recall@1": round(sum(r <= 1 for r in ranks) / n, 6) if n else None,
        "recall@5": round(sum(r <= 5 for r in ranks) / n, 6) if n else None,
        "recall@10": round(sum(r <= 10 for r in ranks) / n, 6) if n else None,
        "mrr": round(sum(1.0 / r for r in ranks) / n, 6) if n else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/sample"))
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("artifacts/alignment/whole_molecule_only.pt"),
    )
    parser.add_argument("--out", type=Path, default=Path("reports/semantic_index_eval.json"))
    parser.add_argument("--md", type=Path, default=Path("reports/semantic_index_eval.md"))
    args = parser.parse_args()

    ds = Dataset.load(args.data)
    model, payload = load_alignment_checkpoint(args.checkpoint)
    ids = [e.entity_id for e in ds.entities]
    data = build_alignment_data(
        ds, args.data, ids, scaffold_vocab=payload.get("scaffold_vocab", {})
    )
    t0 = time.perf_counter()
    emb = embed_alignment_modalities(model, data)
    embed_ms = (time.perf_counter() - t0) * 1000
    modalities = ("structure", "image", "description", "name")
    directions = {
        "structure->image": ("structure", "image"),
        "image->structure": ("image", "structure"),
        "structure->description": ("structure", "description"),
        "description->structure": ("description", "structure"),
        "structure->name": ("structure", "name"),
        "name->structure": ("name", "structure"),
    }
    indexes: dict = {}
    for mod in modalities:
        vec = emb[mod].detach().cpu().numpy().astype(np.float32)
        t1 = time.perf_counter()
        idx = VectorIndex(vec, ids, backend="faiss")
        build_ms = (time.perf_counter() - t1) * 1000
        nidx = VectorIndex(vec, ids, backend="numpy")
        # Confirm FAISS and NumPy give the same top-5 set for every query.
        agree = True
        for i in range(len(ids)):
            a = [x[0] for x in idx.search(vec[i], top_k=5)]
            b = [x[0] for x in nidx.search(vec[i], top_k=5)]
            if set(a) != set(b):
                agree = False
                break
        indexes[mod] = {
            "backend": idx.backend,
            "dim": int(vec.shape[1]),
            "gallery_size": len(ids),
            "build_ms": round(build_ms, 3),
            "faiss_numpy_top5_set_agree": agree,
        }
    direction_results = {}
    for name, (qmod, gmod) in directions.items():
        q = emb[qmod].detach().cpu().numpy().astype(np.float32)
        g = emb[gmod].detach().cpu().numpy().astype(np.float32)
        idx = VectorIndex(g, ids, backend="faiss")
        ranks: list[int] = []
        latencies = []
        for i in range(len(ids)):
            s = time.perf_counter()
            hits = idx.search(q[i], top_k=10)
            latencies.append((time.perf_counter() - s) * 1000)
            rank = next(
                (j + 1 for j, (eid, _) in enumerate(hits) if eid == ids[i]),
                99,
            )
            ranks.append(rank)
        metrics = _metrics_from_rankings(ranks)
        metrics["latency_ms_mean"] = round(float(np.mean(latencies)), 4)
        direction_results[name] = metrics
    report = {
        "name": "semantic-index-eval-v1",
        "checkpoint": str(args.checkpoint),
        "checkpoint_extra": payload.get("extra", {}),
        "backend": "faiss-cpu 1.16.1 IndexFlatIP; numpy fallback cross-check",
        "embedding_seconds": round(embed_ms / 1000, 3),
        "indexes": indexes,
        "directions": direction_results,
        "notes": [
            "All 28 entities are used as both queries and galleries for this index sanity evaluation; these are index mechanics, not held-out generalization.",
            "Vectors are L2-normalized from the 500-epoch whole-molecule alignment checkpoint.",
            "Exact hash index and substructure graph index results are in reports/prototype_benchmark.md.",
        ],
    }
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    lines = [
        "# FAISS 语义索引评测",
        "",
        f"checkpoint：`{args.checkpoint}`；FAISS backend 可用于全部四个模态 gallery。",
        "",
        "| 模态索引 | dim | gallery | build_ms | FAISS=NumPy |",
        "| --- | ---: | ---: | ---: | --- |",
    ]
    for mod, info in indexes.items():
        lines.append(
            f"| {mod} | {info['dim']} | {info['gallery_size']} | {info['build_ms']} | {info['faiss_numpy_top5_set_agree']} |"
        )
    lines += [
        "",
        "## 端到端 FAISS 检索（28 条诊断查询）",
        "",
        "| 方向 | R@1 | R@5 | R@10 | MRR | 平均延迟 ms |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, m in direction_results.items():
        lines.append(
            f"| {name} | {m['recall@1']:.3f} | {m['recall@5']:.3f} | {m['recall@10']:.3f} | {m['mrr']:.3f} | {m['latency_ms_mean']} |"
        )
    lines += [
        "",
        "说明：这里使用全部 28 实体作查询与 gallery，只用于验证 FAISS 索引与向量检索链路；"
        "留出集与未见骨架的泛化数字见 frozen 评测报告。",
        "",
    ]
    args.md.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
