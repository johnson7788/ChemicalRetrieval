#!/usr/bin/env python3
"""Evaluate the saved DECIMER predictions and write an OCSR control report."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from chemretrieval.dataset import Dataset
from chemretrieval.ocsr import evaluate_ocsr_predictions


def render_markdown(report: dict) -> str:
    return "\n".join(
        [
            "# OCSR image retrieval control (DECIMER-V2)",
            "",
            f"模型：{report.get('model_version')}；图像数：{report['n_images']}。",
            "",
            "流程：结构式图片 → DECIMER SMILES → 标准化 → 精确查表；"
            "同时用预测 SMILES 的 Morgan/Tanimoto 检索结构候选。",
            "",
            "| 指标 | 数值 |",
            "| --- | ---: |",
            f"| 可解析 SMILES 率 | {report['valid_smiles_rate']:.3f} |",
            f"| 精确 canonical 匹配率 | {report['exact_canonical_match_rate']:.3f} |",
            f"| 精确 hash 查找 Top-1 | {report['exact_lookup_top1_accuracy']:.3f} |",
            f"| Morgan/Tanimoto 检索 Top-1 | {report['fingerprint_retrieval_top1_accuracy']:.3f} |",
            f"| Morgan/Tanimoto 检索 Top-5 | {report['fingerprint_retrieval_top5_accuracy']:.3f} |",
            f"| 预测 SMILES 与真值的平均 Tanimoto | {report['mean_tanimoto_to_truth']:.3f} |",
            f"| 失败/误检数 | {report['failure_count']} |",
            "",
            "## 同查询子集对照（val/test）",
            "",
            "| split | 图像数 | 精确 canonical 匹配 | 指纹检索 Top-1 | 平均 Tanimoto |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]
        + [
            f"| {name} | {m['n_images']} | {m['exact_canonical_match_rate']:.3f} | "
            f"{m['fingerprint_retrieval_top1_accuracy']:.3f} | {m['mean_tanimoto_to_truth']:.3f} |"
            for name, m in report.get("by_split", {}).items()
        ]
        + [
            "",
            "## 对照解读",
            "",
            "这是**专用 OCSR 模型**的图片检索对照组：把图识成 SMILES，再走精确或指纹查找。"
            "它不需要端到端视觉-结构对齐训练；与该端的共享表征检索模型不是同一个方法。",
            "",
            "## 失败样例",
            "",
        ]
        + [
            f"- {d.get('name', d.get('entity_id'))}: {d.get('error', '') or ''} "
            f"pred={str(d.get('predicted_smiles'))[:120]} "
            f"nearest={d.get('nearest_name', '')} tanimoto={d.get('tanimoto_to_truth', '')}"
            for d in report.get("failure_examples", [])[:12]
        ]
        + ["", "完整明细在 JSON 的 details 数组中。", ""]
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/sample"))
    parser.add_argument(
        "--predictions",
        type=Path,
        default=Path("data/sample/ocsr_decimer_predictions.json"),
    )
    parser.add_argument("--out", type=Path, default=Path("reports/ocsr_baseline.json"))
    parser.add_argument("--md", type=Path, default=Path("reports/ocsr_baseline.md"))
    args = parser.parse_args()
    ds = Dataset.load(args.data)
    payload = json.loads(args.predictions.read_text(encoding="utf-8"))
    report = evaluate_ocsr_predictions(ds, payload["records"])
    report["model_version"] = f"DECIMER {payload.get('version', 'unknown')}"
    report["source_predictions"] = str(args.predictions)
    report["evaluation_note"] = (
        "OCSR baseline on the 28 seed images; a prediction must be parseable by RDKit to be a valid SMILES."
    )
    splits_path = args.data / "splits.json"
    if splits_path.exists():
        splits = json.loads(splits_path.read_text(encoding="utf-8"))["entity_split"]
        for split_name in ("val", "test"):
            ids = set(splits.get(split_name, []))
            subset = [r for r in payload["records"] if r["entity_id"] in ids]
            subset_report = evaluate_ocsr_predictions(ds, subset)
            report.setdefault("by_split", {})[split_name] = {
                key: subset_report[key]
                for key in (
                    "n_images",
                    "valid_smiles_rate",
                    "exact_canonical_match_rate",
                    "fingerprint_retrieval_top1_accuracy",
                    "fingerprint_retrieval_top5_accuracy",
                    "mean_tanimoto_to_truth",
                )
            }
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    args.md.write_text(render_markdown(report), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k not in {"details", "failure_examples"}}, ensure_ascii=False, indent=2))
    print(f"wrote {args.out} and {args.md}")


if __name__ == "__main__":
    main()
