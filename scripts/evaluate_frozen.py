#!/usr/bin/env python3
"""Frozen-model evaluation: entity test and unseen-scaffold test."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from chemretrieval.dataset import Dataset
from chemretrieval.fingerprints import MorganEncoder, tanimoto_matrix
from chemretrieval.normalize import scaffold_smiles
from chemretrieval.ocsr import evaluate_ocsr_predictions
from chemretrieval.retrieval import ChemRetrievalEngine
from chemretrieval.training.alignment import (
    build_alignment_data,
    embed_alignment_modalities,
    evaluate_alignment_gallery,
    load_alignment_checkpoint,
)
from chemretrieval.training.pretrain import embed_graphs, load_graph_checkpoint


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _same_scaffold_metrics(
    scores: np.ndarray,
    query_indices: list[int],
    scaffold_labels: list[str],
) -> dict:
    """Retrieval metrics on a full gallery; self is excluded."""

    rows = []
    for i in query_indices:
        rel = np.array(
            [j != i and scaffold_labels[j] == scaffold_labels[i] for j in range(len(scaffold_labels))]
        )
        if not rel.any():
            continue
        ranked = np.argsort(-scores[i], kind="stable")
        ranked = ranked[ranked != i]
        hit_ks = {
            k: float(rel[ranked[:k]].sum() / rel.sum()) for k in (1, 5, 10)
        }
        first = next(pos for pos, idx in enumerate(ranked.tolist()) if rel[idx])
        rows.append((hit_ks, 1.0 / (first + 1)))
    n = len(rows)
    return {
        "n_queries": n,
        "recall@1": round(float(np.mean([r[0][1] for r in rows])), 6) if n else None,
        "recall@5": round(float(np.mean([r[0][5] for r in rows])), 6) if n else None,
        "recall@10": round(float(np.mean([r[0][10] for r in rows])), 6) if n else None,
        "mrr": round(float(np.mean([r[1] for r in rows])), 6) if n else None,
    }


def _alignment_gallery(
    query_ids: list[str],
    all_ids: list[str],
    payload: dict,
    model,
    dataset: Dataset,
    data_dir: str,
) -> tuple[dict, dict]:
    gallery = build_alignment_data(
        dataset, data_dir, all_ids, scaffold_vocab=payload.get("scaffold_vocab", {})
    )
    queries = build_alignment_data(
        dataset, data_dir, query_ids, scaffold_vocab=payload.get("scaffold_vocab", {})
    )
    gallery_result = evaluate_alignment_gallery(model, queries, gallery)
    emb = embed_alignment_modalities(model, gallery)
    scaffolds = [
        scaffold_smiles(e.canonical_smiles) or "__ACYCLIC__" for e in dataset.entities
    ]
    # structure->structure same-scaffold similarity from the unified structure embedding
    s = emb["structure"].detach().cpu().numpy()
    sim = s @ s.T
    id_to_i = {eid: i for i, eid in enumerate(all_ids)}
    qidx = [id_to_i[eid] for eid in query_ids]
    ss = _same_scaffold_metrics(sim, qidx, scaffolds)
    return gallery_result, ss


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/sample"))
    parser.add_argument("--out", type=Path, default=Path("reports/frozen_eval.json"))
    parser.add_argument("--md", type=Path, default=Path("reports/frozen_eval.md"))
    args = parser.parse_args()

    ds = Dataset.load(args.data)
    by_id = ds.entity_by_id()
    ids = [e.entity_id for e in ds.entities]
    splits = json.loads((args.data / "splits.json").read_text(encoding="utf-8"))
    entity_test = splits["entity_split"]["test"]
    entity_train = splits["entity_split"]["train"]
    scaf_test = splits["scaffold_split"]["test"]
    scaf_train = splits["scaffold_split"]["train"]
    scaffolds = {
        e.entity_id: scaffold_smiles(e.canonical_smiles) or "__ACYCLIC__"
        for e in ds.entities
    }
    label_list = [scaffolds[eid] for eid in ids]

    # fingerprints
    morgan = MorganEncoder().encode_entities(ds.entities)
    fp_scores = np.stack([tanimoto_matrix(morgan[i], morgan) for i in range(len(ids))])
    idx_of = {eid: i for i, eid in enumerate(ids)}

    # checkpoints used in the report (hashed before and after evaluation)
    checkpoint_paths = [
        Path("artifacts/alignment/whole_molecule_only.pt"),
        Path("artifacts/graph_pretrain/graph.pt"),
        Path("artifacts/scaffold_holdout/alignment.pt"),
        Path("artifacts/scaffold_holdout/graph.pt"),
    ]
    data_files = [
        args.data / "entities.jsonl",
        args.data / "modalities.jsonl",
        args.data / "manifest.json",
        args.data / "splits.json",
    ]
    hash_before = {
        str(p): _sha256(p) for p in checkpoint_paths + data_files
    }

    # OCSR predictions are a fixed specialist baseline
    oc = json.loads((args.data / "ocsr_decimer_predictions.json").read_text(encoding="utf-8"))

    def ocsr_for(query_ids: list[str]) -> dict:
        wanted = set(query_ids)
        subset = [r for r in oc["records"] if r["entity_id"] in wanted]
        r = evaluate_ocsr_predictions(ds, subset)
        return {
            "n_images": r["n_images"],
            "valid_smiles_rate": r["valid_smiles_rate"],
            "exact_canonical_match_rate": r["exact_canonical_match_rate"],
            "fingerprint_retrieval_top1_accuracy": r["fingerprint_retrieval_top1_accuracy"],
            "fingerprint_retrieval_top5_accuracy": r["fingerprint_retrieval_top5_accuracy"],
            "mean_tanimoto_to_truth": r["mean_tanimoto_to_truth"],
        }

    def evaluate_setting(prefix: str, query_ids: list[str], graph_ckpt: Path, align_ckpt: Path, payload_holder: dict):
        model, payload = load_alignment_checkpoint(align_ckpt)
        gallery_result, unified_ss = _alignment_gallery(
            query_ids, ids, payload, model, ds, str(args.data)
        )
        graph_model = load_graph_checkpoint(graph_ckpt)
        graphs = [g for g in build_alignment_data(ds, args.data, ids, scaffold_vocab={}).graphs]
        graph_emb = embed_graphs(graph_model, graphs).detach().cpu().numpy()
        graph_scores = graph_emb @ graph_emb.T
        qidx = [idx_of[eid] for eid in query_ids]
        graph_ss = _same_scaffold_metrics(graph_scores, qidx, label_list)
        fp_ss = _same_scaffold_metrics(fp_scores, qidx, label_list)
        return {
            "query_ids": query_ids,
            "query_names": [by_id[eid].name for eid in query_ids],
            "gallery_size": len(ids),
            "unified_model": {
                "checkpoint": str(align_ckpt),
                "structure_to_structure_same_scaffold": unified_ss,
                "cross_modal": gallery_result,
            },
            "graph_only_baseline": {
                "checkpoint": str(graph_ckpt),
                "structure_to_structure_same_scaffold": graph_ss,
            },
            "fingerprint_baseline": {
                "structure_to_structure_same_scaffold": fp_ss,
            },
            "ocsr_specialist_image_to_structure": ocsr_for(query_ids),
        }

    entity_result = evaluate_setting(
        "entity_test",
        entity_test,
        Path("artifacts/graph_pretrain/graph.pt"),
        Path("artifacts/alignment/whole_molecule_only.pt"),
        {},
    )
    scaffold_result = evaluate_setting(
        "scaffold_test",
        scaf_test,
        Path("artifacts/scaffold_holdout/graph.pt"),
        Path("artifacts/scaffold_holdout/alignment.pt"),
        {},
    )

    hash_after = {str(p): _sha256(p) for p in checkpoint_paths + data_files}
    if hash_after != hash_before:
        raise SystemExit("model weights changed during frozen evaluation")

    report = {
        "name": "frozen-eval-v1",
        "evaluated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"]).decode().strip(),
        "frozen": True,
        "hash_check": {"all_unchanged": True, "sha256": hash_before},
        "scaffold_context": {
            "entity_test_query_scaffolds_seen_in_entity_train": sorted(
                set(scaffolds[eid] for eid in entity_test)
                & set(scaffolds[eid] for eid in entity_train)
            ),
            "scaffold_test_query_scaffolds_seen_in_scaffold_train": sorted(
                set(scaffolds[eid] for eid in scaf_test)
                & set(scaffolds[eid] for eid in scaf_train)
            ),
            "scaffold_test_scaffolds": sorted(set(scaffolds[eid] for eid in scaf_test)),
            "entity_test_scaffolds": sorted(set(scaffolds[eid] for eid in entity_test)),
        },
        "settings": {
            "entity_test": entity_result,
            "unseen_scaffold_test": scaffold_result,
        },
        "notes": [
            "All evaluation runs in eval/no_grad; no weight updates; checkpoint hashes unchanged before/after.",
            "unseen_scaffold_test uses a model trained only on scaffold_split.train (19 entities); its test is 4 xanthines whose Murcko scaffold is absent from train.",
            "entity_test is the held-out entity_split.test (3 entities); its scaffolds also appear in entity_split.train.",
            "Fingerprint and graph-only baselines are structure-to-structure same-scaffold retrieval. OCSR is image->structure via DECIMER predicted SMILES + Morgan retrieval. Unified model covers all six cross-modal directions plus structure->structure.",
            "Samples are extremely small (3 and 4 queries); treated as descriptive pipeline/stage acceptance, not significant generalization claims.",
        ],
    }
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    lines = [
        "# 冻结模型评测（留出测试集 + 未见骨架）",
        "",
        f"- entity test：{len(entity_test)} 个留出实体；scaffold test：{len(scaf_test)} 个未见骨架 query。",
        "- 全部 eval/no_grad；checkpoint SHA-256 前后一致。",
        "- 统一模型：whole_molecule_only（entity split / scaffold-holdout split）。",
        "- 图/指纹/OCSR baseline 的覆盖范围见 JSON notes；“—” 表示该基线没有这种跨模态方向。",
        "",
    ]
    for setting, result in report["settings"].items():
        lines += [f"## {setting}", "", "| 方法/方向 | R@1 | R@5 | R@10 | MRR |",
                  "| --- | ---: | ---: | ---: | ---: |"]
        for label, m in [
            ("fingerprint · structure→structure", result["fingerprint_baseline"]["structure_to_structure_same_scaffold"]),
            ("graph-only · structure→structure", result["graph_only_baseline"]["structure_to_structure_same_scaffold"]),
            ("unified · structure→structure", result["unified_model"]["structure_to_structure_same_scaffold"]),
        ]:
            lines.append(f"| {label} | {m['recall@1']:.3f} | {m['recall@5']:.3f} | {m['recall@10']:.3f} | {m['mrr']:.3f} |")
        for name, m in result["unified_model"]["cross_modal"]["directions"].items():
            lines.append(f"| unified · {name} | {m['recall@1']:.3f} | {m['recall@5']:.3f} | {m['recall@10']:.3f} | {m['mrr']:.3f} |")
        oc = result["ocsr_specialist_image_to_structure"]
        lines.append(
            f"| OCSR specialist · image→structure | R@1 {oc['fingerprint_retrieval_top1_accuracy']:.3f} | R@5 {oc['fingerprint_retrieval_top5_accuracy']:.3f} | — | — |"
        )
        lines += ["", f"OCSR canonical match rate: {oc['exact_canonical_match_rate']:.3f}；valid SMILES: {oc['valid_smiles_rate']:.3f}", ""]
    lines += [
        "## 说明",
        "",
        "- entity_test 的骨架在 entity train 出现过，因此它不是未见骨架评测。",
        "- unseen_scaffold_test 由 scaffold_split.train（19 实体）从随机初始化重训图编码器 60 epoch + 对齐 500 epoch；scaffold_split.test 的 4 个 xanthine 骨架未出现在训练中。",
        "- 这些是 3/4 个 query 的极小样本，不作显著性/泛化结论。",
        "",
    ]
    args.md.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
