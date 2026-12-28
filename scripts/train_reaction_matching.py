#!/usr/bin/env python3
"""Train reaction-context -> product matching on the ORD seed."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from chemretrieval.encoders.graph import (
    GraphEncoderConfig,
    MolecularGraphEncoder,
    num_parameters,
)
from chemretrieval.encoders.reaction import ReactionEncoderConfig, ReactionMatchingModel
from chemretrieval.reaction_data import load_reaction_seed
from chemretrieval.training.pretrain import seed_everything
from chemretrieval.training.reaction_matching import (
    ReactionMatchingConfig,
    _representatives,
    product_to_reaction_metrics,
    reaction_metrics,
    train_reaction_matching,
)


def render_markdown(report: dict) -> str:
    lines = [
        "# 反应编码器与产物匹配（第 7–8 周）",
        "",
        "查询 = 反应物 + 条件（温度/溶剂/催化剂/试剂）；候选 = 全部 "
        f"{report['dataset']['n_unique_products']} 个唯一产物；产物不进入查询编码。",
        "",
        "## 模型",
        "",
        "- 复用图编码器（来自 `artifacts/graph_pretrain/graph.pt`），联合训练。",
        "- ReactionContextEncoder：2 个反应物图向量均值池化 + 条件 512 维 hashing 文本特征 → 适配 → 融合 MLP → 64 维 L2 归一化向量。",
        "- 产物侧：图向量 → product_proj → 64 维归一化向量。",
        f"- 损失：对称 InfoNCE（T={report['config']['temperature']}）+ "
        f"{report['config']['matching_weight']} × 对角匹配 BCE。",
        f"- 训练：{report['config']['epochs']} epoch，{report['n_train_reactions']} 条代表反应（每产物取最高收率一条，避免 InfoNCE 的假负例）。",
        "",
        "## 检索结果",
        "",
        "| split | reactions | R@1 | R@5 | R@10 | MRR |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for split in ("val", "test"):
        m = report["reaction_context_to_product"][split]
        lines.append(
            f"| {split} | {m['n_reactions']} | {m['recall@1']:.3f} | {m['recall@5']:.3f} | "
            f"{m['recall@10']:.3f} | {m['mrr']:.3f} |"
        )
    lines += ["", "反向（产物 → 反应记录，候选为全部 750 条反应）：", ""]
    for split in ("val", "test"):
        m = report["product_to_reaction"][split]
        lines.append(
            f"- {split}: R@1={m['recall@1']:.3f}, R@5={m['recall@5']:.3f}, MRR={m['mrr']:.3f}"
        )
    lines += ["", "## 失败样例（test reaction→product Top-1）", ""]
    for err in report["reaction_context_to_product"]["test"]["top1_errors"][:5]:
        lines.append(
            f"- {err['reaction_id']} 真实产物 {err['true_product'][:70]} → 预测 "
            f"{err['predicted_product'][:70]}（真值排名第 {err['target_rank']}）"
        )
    lines += [
        "",
        "## 限制",
        "",
        "- 这是 ORD 一个 285KB 分片上的 750 条反应（按产物分组切分，454 个唯一产物），不是完整 ORD/USPTO。",
        "- 未做 yield 敏感性分析；每产物最高收率代表反应可能偏向简单实例。",
        "- 这里的“反应决策”只做上下文→产物检索，不是反应产率预测或逆合成。",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/reactions/ord_seed"))
    parser.add_argument(
        "--graph-checkpoint",
        type=Path,
        default=Path("artifacts/graph_pretrain/graph.pt"),
    )
    parser.add_argument("--out", type=Path, default=Path("artifacts/reaction_matching"))
    parser.add_argument("--report", type=Path, default=Path("reports/reaction_matching.json"))
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    seed_everything(args.seed)
    seed = load_reaction_seed(args.data)
    ckpt = torch.load(args.graph_checkpoint, map_location="cpu", weights_only=False)
    graph_config = GraphEncoderConfig(**ckpt["model_config"])
    graph_encoder = MolecularGraphEncoder(graph_config)
    graph_encoder.load_state_dict(ckpt["state_dict"])
    reaction_config = ReactionEncoderConfig(
        graph_hidden_dim=graph_config.hidden_dim,
        condition_dim=512,
        condition_hidden_dim=96,
        output_dim=64,
    )
    model = ReactionMatchingModel(graph_encoder, reaction_config)
    config = ReactionMatchingConfig(epochs=args.epochs, seed=args.seed)
    checkpoint = args.out / "reaction_matcher.pt"
    history = train_reaction_matching(
        seed, model, config=config, checkpoint_path=checkpoint
    )
    val = reaction_metrics(model, seed, "val")
    test = reaction_metrics(model, seed, "test")
    p2r_val = product_to_reaction_metrics(model, seed, "val")
    p2r_test = product_to_reaction_metrics(model, seed, "test")
    report = {
        "name": "reaction-matching-v1",
        "dataset": {
            "manifest": seed.manifest,
            "n_reactions": len(seed.reactions),
            "n_unique_products": len(seed.product_gallery()),
            "n_unique_reactants": len(
                {x for r in seed.reactions for x in r.reactants}
            ),
            "split_reaction_counts": {
                k: len(v) for k, v in seed.splits.items()
            },
            "split_product_counts": {
                k: len(v) for k, v in seed.product_splits.items()
            },
        },
        "config": config.to_dict(),
        "reaction_encoder_config": reaction_config.to_dict(),
        "graph_encoder_config": graph_config.to_dict(),
        "n_parameters": num_parameters(model),
        "n_train_reactions": len(
            _representatives(seed.reactions_for_split("train"), True)
        ),
        "history": history,
        "reaction_context_to_product": {"val": val, "test": test},
        "product_to_reaction": {"val": p2r_val, "test": p2r_test},
        "chance_top1": round(1 / len(seed.product_gallery()), 6),
        "checkpoint": str(checkpoint),
        "notes": [
            "Train/val/test split by product canonical SMILES; no product crosses splits.",
            "Query encoder sees reactants and conditions only (product is NOT an input).",
            "Each training product has one representative reaction (highest yield, deterministic tie-break) so in-batch negatives are true negatives.",
            "Small ORD shard; not full ORD/USPTO and not a reaction outcome predictor.",
        ],
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    args.report.with_suffix(".md").write_text(render_markdown(report), encoding="utf-8")
    print(
        json.dumps(
            {
                "test_reaction_to_product": {
                    k: test[k] for k in ("n_reactions", "recall@1", "recall@5", "recall@10", "mrr")
                },
                "test_product_to_reaction": p2r_test,
                "chance_top1": report["chance_top1"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    print(f"wrote {args.report}")


if __name__ == "__main__":
    main()
