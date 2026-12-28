"""Reproducible baseline benchmark for the ChemRetrieval-FM prototype."""

from __future__ import annotations

import json
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean, median
from typing import Any

import numpy as np
from rdkit import Chem, RDLogger, rdBase

from .dataset import Dataset
from .fingerprints import MorganConfig, MorganEncoder
from .normalize import scaffold_smiles
from .retrieval import ChemRetrievalEngine
from .retrieval.metrics import (
    hit_rate_at_k,
    mean_reciprocal_rank,
    recall_at_k,
)

RDLogger.DisableLog("rdApp.*")


def _random_smiles(smiles: str, seed: int) -> str:
    """Deterministic randomized (non-canonical) SMILES for exact-match tests."""

    rdBase.SeedRandomNumberGenerator(seed)
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"cannot randomize invalid SMILES: {smiles!r}")
    return Chem.MolToSmiles(mol, canonical=False, doRandom=True)


def _latency_ms(values: list[float]) -> dict[str, float]:
    if not values:
        return {}
    return {
        "mean_ms": round(mean(values), 3),
        "median_ms": round(median(values), 3),
        "p95_ms": round(float(np.percentile(values, 95)), 3),
    }


def _scaffold_key(entity) -> str:
    return scaffold_smiles(entity.canonical_smiles) or "__ACYCLIC__"


def run_benchmark(
    data_dir: str | Path,
    config: dict[str, Any],
    *,
    output_path: str | Path | None = None,
) -> dict[str, Any]:
    data_dir = Path(data_dir)
    dataset = Dataset.load(data_dir)
    errors = dataset.validate()
    if errors:
        raise ValueError("dataset validation failed: " + "; ".join(errors))

    seed = int(config.get("seed", 42))
    build_start = time.perf_counter()
    engine = ChemRetrievalEngine(dataset)
    index_build_ms = (time.perf_counter() - build_start) * 1000

    report: dict[str, Any] = {
        "name": config.get("name", "chemretrieval-prototype"),
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "config": config,
        "dataset": {
            "path": str(data_dir),
            "entity_count": len(dataset.entities),
            "metadata": dataset.metadata,
            "coverage": dataset.coverage(),
            "scaffold_count": len({_scaffold_key(e) for e in dataset.entities}),
        },
        "baseline": {
            "name": "Morgan fingerprint + Tanimoto",
            "config": MorganConfig().__dict__,
            "neural_model": None,
            "note": "Unsupervised deterministic baseline; no trained weights.",
        },
        "index_build_ms": round(index_build_ms, 3),
        "index_sizes": {
            "entities_indexed": len(dataset.entities),
            "exact_index_entries": len(dataset.entities),
            "substructure_molecules": len(engine.substructure._mols),
            "fingerprint_matrix_shape": list(engine.similarity._matrix.shape),
            "fingerprint_bytes": int(engine.similarity._matrix.nbytes),
        },
    }

    # ---------------------------------------------------------------- exact
    exact_cfg = config.get("exact", {})
    exact_top_k = int(exact_cfg.get("top_k", 10))
    per_entity = int(exact_cfg.get("queries_per_entity", 2))
    exact_latencies: list[float] = []
    exact_errors: list[dict[str, Any]] = []
    exact_top1: list[float] = []
    exact_mrr: list[float] = []
    exact_hits_at_k: list[float] = []
    n_exact = 0
    for idx, entity in enumerate(dataset.entities):
        for variant in range(per_entity):
            if variant == 0:
                query = entity.canonical_smiles
            else:
                query = _random_smiles(
                    entity.canonical_smiles,
                    seed + idx * 97 + variant,
                )
            start = time.perf_counter()
            response = engine.search_exact(
                query, top_k=exact_top_k, include_vectors=False
            )
            exact_latencies.append((time.perf_counter() - start) * 1000)
            n_exact += 1
            ranked = [hit.entity_id for hit in response.results]
            if not response.ok:
                exact_errors.append(
                    {
                        "entity_id": entity.entity_id,
                        "variant": variant,
                        "query": query,
                        "errors": response.errors,
                    }
                )
                continue
            exact_top1.append(float(ranked[:1] == [entity.entity_id]))
            exact_mrr.append(mean_reciprocal_rank(ranked, [entity.entity_id]))
            exact_hits_at_k.append(
                hit_rate_at_k(ranked, [entity.entity_id], exact_top_k)
            )
    report["exact"] = {
        "n_queries": n_exact,
        "top_k": exact_top_k,
        "top1_accuracy": round(mean(exact_top1), 6) if exact_top1 else None,
        "mrr": round(mean(exact_mrr), 6) if exact_mrr else None,
        f"hit_rate@{exact_top_k}": round(mean(exact_hits_at_k), 6)
        if exact_hits_at_k
        else None,
        "errors": exact_errors,
        "latency": _latency_ms(exact_latencies),
    }

    # ----------------------------------------------------------- similarity
    sim_cfg = config.get("similarity", {})
    ks = [int(k) for k in sim_cfg.get("top_k", [1, 5, 10])]
    max_k = max(ks)
    groups: dict[str, set[str]] = defaultdict(set)
    for entity in dataset.entities:
        groups[_scaffold_key(entity)].add(entity.entity_id)
    sim_rows: list[dict[str, Any]] = []
    skipped: list[str] = []
    sim_latencies: list[float] = []
    for entity in dataset.entities:
        relevant = groups[_scaffold_key(entity)] - {entity.entity_id}
        if not relevant:
            skipped.append(entity.entity_id)
            continue
        start = time.perf_counter()
        response = engine.search_similar(
            entity.canonical_smiles,
            top_k=max_k,
            exclude_entity_ids=[entity.entity_id],
            include_vectors=False,
        )
        sim_latencies.append((time.perf_counter() - start) * 1000)
        if not response.ok:
            sim_rows.append(
                {
                    "entity_id": entity.entity_id,
                    "errors": response.errors,
                    "n_relevant": len(relevant),
                }
            )
            continue
        ranked = [hit.entity_id for hit in response.results]
        row: dict[str, Any] = {
            "entity_id": entity.entity_id,
            "name": entity.name,
            "scaffold": _scaffold_key(entity),
            "n_relevant": len(relevant),
            "self_in_ranking": entity.entity_id in ranked,
            "mrr": round(mean_reciprocal_rank(ranked, relevant), 6),
            "hit@1": round(hit_rate_at_k(ranked, relevant, 1), 6),
        }
        for k in ks:
            row[f"recall@{k}"] = round(recall_at_k(ranked, relevant, k), 6)
        sim_rows.append(row)
    valid_sim_rows = [row for row in sim_rows if "errors" not in row]
    sim_metrics: dict[str, Any] = {
        "n_queries": len(sim_rows),
        "n_skipped_no_relevant": len(skipped),
        "skipped_entity_ids": skipped,
        "n_errors": len(sim_rows) - len(valid_sim_rows),
    }
    if valid_sim_rows:
        sim_metrics["mrr"] = round(mean(row["mrr"] for row in valid_sim_rows), 6)
        sim_metrics["hit@1"] = round(mean(row["hit@1"] for row in valid_sim_rows), 6)
        for k in ks:
            sim_metrics[f"recall@{k}"] = round(
                mean(row[f"recall@{k}"] for row in valid_sim_rows), 6
            )
    sim_metrics["worst_queries"] = sorted(
        valid_sim_rows, key=lambda row: (row[f"recall@{max_k}"], row["mrr"], row["entity_id"])
    )[:5]
    sim_metrics["latency"] = _latency_ms(sim_latencies)
    report["similarity_scaffold"] = sim_metrics
    report["similarity_per_query"] = sim_rows

    # ---------------------------------------------------------- substructure
    sub_cfg = config.get("substructure", {})
    sub_top_k = int(sub_cfg.get("top_k", len(dataset.entities)))
    sub_latencies: list[float] = []
    sub_reports: list[dict[str, Any]] = []
    for query in sub_cfg.get("queries", []):
        pattern = Chem.MolFromSmarts(query)
        if pattern is None:
            sub_reports.append(
                {
                    "query": query,
                    "valid_smarts": False,
                    "error": "RDKit could not parse benchmark SMARTS",
                }
            )
            continue
        expected = {
            entity.entity_id
            for entity in dataset.entities
            if Chem.MolFromSmiles(entity.canonical_smiles).GetSubstructMatches(pattern)
        }
        start = time.perf_counter()
        response = engine.search_substructure(
            query, top_k=sub_top_k, include_vectors=False
        )
        sub_latencies.append((time.perf_counter() - start) * 1000)
        ranked = [hit.entity_id for hit in response.results]
        sub_reports.append(
            {
                "query": query,
                "valid_smarts": True,
                "n_expected": len(expected),
                "n_returned": len(ranked),
                "set_equal": set(ranked) == expected,
                "recall@10": round(recall_at_k(ranked, expected, 10), 6)
                if expected
                else None,
                "errors": response.errors,
            }
        )
    valid_sub = [row for row in sub_reports if row.get("valid_smarts")]
    report["substructure"] = {
        "n_queries": len(valid_sub),
        "all_queries_valid": all(row.get("valid_smarts", False) for row in sub_reports),
        "set_match_rate": round(mean(float(row["set_equal"]) for row in valid_sub), 6)
        if valid_sub
        else None,
        "n_errors": sum(1 for row in valid_sub if row.get("errors")),
        "per_query": sub_reports,
        "latency": _latency_ms(sub_latencies),
    }

    # --------------------------------------------------------- invalid input
    invalid_results: list[dict[str, Any]] = []
    for mode, queries in config.get("invalid_inputs", {}).items():
        for query in queries:
            try:
                response = engine.search(
                    query, mode=mode, top_k=5, include_vectors=False
                )
                returned_error = bool(response.errors)
                returned_results = len(response.results)
                codes = [e["code"] for e in response.errors]
                exception = None
            except Exception as exc:  # benchmark records unexpected raises
                returned_error = False
                returned_results = None
                codes = []
                exception = f"{type(exc).__name__}: {exc}"
            invalid_results.append(
                {
                    "mode": mode,
                    "query": query,
                    "raised_exception": exception,
                    "error_codes": codes,
                    "returned_results": returned_results,
                    "passed": exception is None
                    and returned_error
                    and returned_results == 0,
                }
            )
    report["invalid_input"] = {
        "n_tests": len(invalid_results),
        "n_passed": sum(1 for row in invalid_results if row["passed"]),
        "pass_rate": round(
            mean(float(row["passed"]) for row in invalid_results), 6
        )
        if invalid_results
        else None,
        "results": invalid_results,
    }

    # -------------------------------------------------------- vector index
    # A deterministic smoke check of the dense-candidate backend, separate
    # from the fingerprint baseline. It exercises FAISS (when installed).
    try:
        rng = np.random.default_rng(seed)
        dimensions = 64
        vectors = rng.normal(size=(len(dataset.entities), dimensions)).astype(
            np.float32
        )
        from .retrieval import VectorIndex

        vector_index = VectorIndex(
            vectors, [e.entity_id for e in dataset.entities], backend="auto"
        )
        got = vector_index.search(vectors[0], top_k=3)
        report["vector_index_smoke"] = {
            "backend": vector_index.backend,
            "dimension": dimensions,
            "top1_id": got[0][0],
            "top1_is_index_row_0": got[0][0] == dataset.entities[0].entity_id,
        }
    except Exception as exc:
        report["vector_index_smoke"] = {"error": f"{type(exc).__name__}: {exc}"}

    report["overall"] = {
        "status": "baseline complete; unified neural model not evaluated",
        "n_entities": len(dataset.entities),
        "notes": [
            "Exact-match queries include randomized SMILES; canonicalization is tested.",
            "Similarity relevance is same Murcko scaffold, independent of Tanimoto.",
            "Substructure expected sets are computed directly with RDKit graph matching.",
            "These metrics validate the baseline pipeline, not a trained ChemRetrieval-FM.",
        ],
    }
    if output_path is not None:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
    return report


def render_markdown(report: dict[str, Any]) -> str:
    """Human-readable summary of a prototype benchmark report."""

    ds = report["dataset"]
    ex = report.get("exact", {})
    sim = report.get("similarity_scaffold", {})
    sub = report.get("substructure", {})
    inv = report.get("invalid_input", {})
    lines = [
        f"# {report['name']} benchmark",
        "",
        f"生成时间：{report.get('generated_at', '')}",
        "",
        "本报告评测确定性 Morgan 指纹基线，不代表已训练的统一神经模型。",
        "",
        "## 数据与基线",
        "",
        f"- 候选库：{ds['entity_count']} 个 PubChem 种子实体；scaffold 数 {ds.get('scaffold_count', '?')}",
        f"- 指纹：Morgan radius={report['baseline']['config'].get('radius')}，"
        f"n_bits={report['baseline']['config'].get('n_bits')}，"
        f"chirality={report['baseline']['config'].get('include_chirality')}",
        f"- 索引构建耗时：{report.get('index_build_ms', 0)} ms",
        "",
        "## 结果",
        "",
        "| 任务 | 查询数 | 指标 | 数值 |",
        "| --- | ---: | --- | ---: |",
    ]
    for k in ("top1_accuracy", "mrr"):
        if ex.get(k) is not None:
            lines.append(f"| 精确匹配 | {ex['n_queries']} | {k} | {ex[k]:.4f} |")
    if ex.get("errors"):
        lines.append(f"| 精确匹配 | {ex['n_queries']} | errors | {len(ex['errors'])} |")
    for key in ("recall@1", "recall@5", "recall@10"):
        if sim.get(key) is not None:
            lines.append(f"| 相似检索（同骨架相关性） | {sim['n_queries']} | {key} | {sim[key]:.4f} |")
    if sim.get("mrr") is not None:
        lines.append(f"| 相似检索 | {sim['n_queries']} | mrr | {sim['mrr']:.4f} |")
    if sim.get("n_skipped_no_relevant"):
        lines.extend(
            ["", f"无相关项的查询已跳过：{sim['n_skipped_no_relevant']} 个。", ""]
        )
    if sub.get("set_match_rate") is not None:
        lines.append(
            f"| 子结构（RDKit 图匹配） | {sub['n_queries']} | set_match_rate | {sub['set_match_rate']:.4f} |"
        )
    if inv.get("pass_rate") is not None:
        lines.append(
            f"| 非法输入处理 | {inv['n_tests']} | pass_rate | {inv['pass_rate']:.4f} |"
        )
    if sub.get("n_errors"):
        lines.append(f"\n子结构错误数：{sub['n_errors']}")
    if sim.get("worst_queries"):
        lines += ["", "## 失败案例（相似检索 recall@10 最低）", ""]
        for row in sim["worst_queries"]:
            lines.append(
                f"- {row['name']}（{row['entity_id']}）：relevant={row['n_relevant']}，"
                f"recall@10={row['recall@10']:.3f}"
            )
    lines += [
        "",
        "## 固定协议",
        "",
        "- 候选库：data/sample 的全部 28 个实体；检索任务不学习参数。",
        "- 精确匹配：每个实体 1 条 canonical SMILES + 1 条随机非 canonical SMILES，共 56 条查询。",
        "- 相似检索：排除自身；相关性定义为同一 Bemis-Murcko 骨架，不用指纹阈值倒推标签。",
        "- 子结构：6 条固定 SMARTS，期望集合由独立 RDKit 图匹配计算。",
        "- 非法输入：空串、非法 SMILES/SMARTS 等须返回错误且不返回结果。",
        "",
        "## 未完成",
        "",
        "图像/文本对齐、GNN 训练、反应检索、困难负样本重排、统一模型与消融实验尚未评估。",
        "",
    ]
    return "\n".join(lines)
