#!/usr/bin/env python3
"""Train the full model and four single-component removals for ablation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from chemretrieval.dataset import Dataset
from chemretrieval.encoders.graph import (
    GraphEncoderConfig,
    GraphFeaturizer,
    MolecularGraphEncoder,
    collate_graphs,
)
from chemretrieval.encoders.multimodal import MultimodalChemModel, MultimodalConfig
from chemretrieval.encoders.reaction import ReactionEncoderConfig, ReactionMatchingModel
from chemretrieval.training.ablation import (
    AblationLossWeights,
    ablation_loss,
)
from chemretrieval.training.alignment import (
    AlignmentConfig,
    build_alignment_data,
    evaluate_alignment_gallery,
)
from chemretrieval.training.pretrain import seed_everything
from chemretrieval.training.reaction_matching import (
    _context_tensors,
    _representatives,
)
from chemretrieval.training.structure_constraints import (
    StructuralConstraintModule,
    fit_scaffold_vocab,
)
from chemretrieval.reaction_data import load_reaction_seed


def _macro(directions: dict, key: str) -> float:
    return round(float(np.mean([m[key] for m in directions.values()])), 6)


def _params(model, constraint, reaction_aux):
    seen = set()
    out = []
    for p in model.parameters():
        if id(p) not in seen:
            out.append(p)
            seen.add(id(p))
    if constraint is not None:
        for p in constraint.parameters():
            if id(p) not in seen:
                out.append(p)
                seen.add(id(p))
    if reaction_aux is not None:
        for p in reaction_aux.parameters():
            if id(p) not in seen:
                out.append(p)
                seen.add(id(p))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/sample"))
    parser.add_argument(
        "--graph-checkpoint",
        type=Path,
        default=Path("artifacts/graph_pretrain/graph.pt"),
    )
    parser.add_argument("--reaction-data", type=Path, default=Path("data/reactions/ord_seed"))
    parser.add_argument("--out", type=Path, default=Path("artifacts/ablation"))
    parser.add_argument("--report", type=Path, default=Path("reports/ablation.json"))
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    ds = Dataset.load(args.data)
    splits = json.loads((args.data / "splits.json").read_text(encoding="utf-8"))["entity_split"]
    train_ids, val_ids, test_ids = splits["train"], splits["val"], splits["test"]
    by_id = ds.entity_by_id()
    graph_ckpt = torch.load(args.graph_checkpoint, map_location="cpu", weights_only=False)
    graph_config = GraphEncoderConfig(**graph_ckpt["model_config"])

    train_graphs = GraphFeaturizer().featurize_entities([by_id[i] for i in train_ids])
    vocab = fit_scaffold_vocab(train_graphs)
    train_data = build_alignment_data(ds, args.data, train_ids, scaffold_vocab=vocab)
    val_data = build_alignment_data(ds, args.data, val_ids, scaffold_vocab=vocab)
    test_data = build_alignment_data(ds, args.data, test_ids, scaffold_vocab=vocab)
    gallery_data = build_alignment_data(
        ds, args.data, [e.entity_id for e in ds.entities], scaffold_vocab=vocab
    )

    # hard negatives mined from training split (same entity IDs as train_data)
    hard_raw = json.loads(Path("reports/hard_negatives_train.json").read_text(encoding="utf-8"))["pairs"]
    id2i = {eid: i for i, eid in enumerate(train_data.entity_ids)}
    anchor_idx, neg_idx = [], []
    for pair in hard_raw:
        if pair["query_id"] in id2i and pair["candidate_id"] in id2i:
            anchor_idx.append(id2i[pair["query_id"]])
            neg_idx.append(id2i[pair["candidate_id"]])
    hard_pair_indices = (
        torch.tensor(anchor_idx, dtype=torch.long),
        torch.tensor(neg_idx, dtype=torch.long),
    )

    # reaction auxiliary loss uses the same graph encoder as the unified model
    reaction_seed = load_reaction_seed(args.reaction_data)
    reaction_records = _representatives(reaction_seed.reactions_for_split("train"), True)
    r_idx, r_batch, r_cond = _context_tensors(reaction_seed, reaction_records)
    reaction_batch = {
        "graph_batch": collate_graphs(reaction_seed.graphs),
        "reactant_idx": r_idx,
        "reactant_batch": r_batch,
        "conditions": r_cond,
        "product_idx": torch.tensor(
            [reaction_seed.graph_index[r.products[0]] for r in reaction_records],
            dtype=torch.long,
        ),
    }

    variant_flags = {
        "full": {"shared_trunk": True, "use_constraints": True, "use_reaction": True, "use_hard": True},
        "without_shared_trunk": {"shared_trunk": False, "use_constraints": True, "use_reaction": True, "use_hard": True},
        "without_local_constraints": {"shared_trunk": True, "use_constraints": False, "use_reaction": True, "use_hard": True},
        "without_reaction_alignment": {"shared_trunk": True, "use_constraints": True, "use_reaction": False, "use_hard": True},
        "without_hard_negatives": {"shared_trunk": True, "use_constraints": True, "use_reaction": True, "use_hard": False},
    }

    report: dict = {
        "name": "ablation-v1",
        "epochs": args.epochs,
        "seed": args.seed,
        "n_train": len(train_data.entity_ids),
        "n_val": len(val_data.entity_ids),
        "n_test": len(test_data.entity_ids),
        "weights": AblationLossWeights().to_dict(),
        "variants": {},
    }
    for name, flags in variant_flags.items():
        print(f"\n=== training {name} === {flags}")
        seed_everything(args.seed)
        graph_encoder = MolecularGraphEncoder(graph_config)
        graph_encoder.load_state_dict(graph_ckpt["state_dict"])
        model = MultimodalChemModel(
            graph_encoder,
            MultimodalConfig(
                encoder_dim=graph_config.hidden_dim,
                shared_trunk=flags["shared_trunk"],
            ),
        )
        constraint = (
            StructuralConstraintModule(
                graph_dim=graph_config.hidden_dim,
                shared_dim=model.embedding_dim,
                n_scaffolds=len(vocab),
            )
            if flags["use_constraints"]
            else None
        )
        reaction_aux = (
            ReactionMatchingModel(
                model.structure_encoder,
                ReactionEncoderConfig(
                    graph_hidden_dim=graph_config.hidden_dim,
                    condition_dim=512,
                    output_dim=64,
                ),
            )
            if flags["use_reaction"]
            else None
        )
        config = AlignmentConfig(
            epochs=args.epochs,
            seed=args.seed,
            use_constraints=flags["use_constraints"],
        )
        params = _params(model, constraint, reaction_aux)
        optimizer = torch.optim.AdamW(params, lr=config.lr, weight_decay=config.weight_decay)
        history = []
        for epoch in range(1, args.epochs + 1):
            model.train()
            if constraint is not None:
                constraint.train()
            if reaction_aux is not None:
                reaction_aux.train()
            optimizer.zero_grad(set_to_none=True)
            loss, parts = ablation_loss(
                model,
                train_data,
                config=config,
                constraint_module=constraint,
                hard_pair_indices=hard_pair_indices if flags["use_hard"] else None,
                reaction_aux=reaction_aux,
                reaction_batch=reaction_batch if flags["use_reaction"] else None,
                weights=AblationLossWeights(),
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 5.0)
            optimizer.step()
            history.append({"epoch": epoch, **parts})
            if epoch == 1 or epoch % 50 == 0 or epoch == args.epochs:
                print(
                    f"epoch {epoch:03d} loss={parts['loss']:.4f}"
                    + (f" reaction={parts.get('reaction', 0.0):.3f}" if flags["use_reaction"] else "")
                    + (f" hard={parts.get('hard_negatives', 0.0):.3f}" if flags["use_hard"] else "")
                )
        val = evaluate_alignment_gallery(model, val_data, gallery_data)
        test = evaluate_alignment_gallery(model, test_data, gallery_data)
        vd, td = val["directions"], test["directions"]
        summary = {
            "test_macro_recall@1": _macro(td, "recall@1"),
            "test_macro_recall@5": _macro(td, "recall@5"),
            "test_macro_recall@10": _macro(td, "recall@10"),
            "test_macro_mrr": _macro(td, "mrr"),
            "val_macro_recall@1": _macro(vd, "recall@1"),
            "test_structure_image_recall@1": td["structure->image"]["recall@1"],
            "test_structure_description_recall@1": td["structure->description"]["recall@1"],
            "test_image_structure_recall@1": td["image->structure"]["recall@1"],
        }
        ckpt_path = args.out / f"{name}.pt"
        torch.save(
            {
                "flags": flags,
                "model_config": model.config.to_dict(),
                "graph_config": graph_config.to_dict(),
                "alignment_config": config.to_dict(),
                "state_dict": model.state_dict(),
                "constraint_state_dict": constraint.state_dict() if constraint else None,
                "reaction_aux_state_dict": reaction_aux.state_dict() if reaction_aux else None,
            },
            ckpt_path,
        )
        report["variants"][name] = {
            "flags": flags,
            "checkpoint": str(ckpt_path),
            "final_loss": history[-1]["loss"],
            "summary": summary,
            "validation": val,
            "test": test,
            "history_tail": history[-3:],
        }

    full_macro = report["variants"]["full"]["summary"]["test_macro_recall@1"]
    full_r5 = report["variants"]["full"]["summary"]["test_macro_recall@5"]
    for name, data in report["variants"].items():
        data["summary"]["delta_test_macro_recall@1_vs_full"] = round(
            data["summary"]["test_macro_recall@1"] - full_macro, 6
        )
        data["summary"]["delta_test_macro_recall@5_vs_full"] = round(
            data["summary"]["test_macro_recall@5"] - full_r5, 6
        )
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    lines = [
        "# 逐项消融实验（统一多模态模型）",
        "",
        f"同一图预训练权重、seed={args.seed}、{args.epochs} epoch；移除一个组件，其余保持不变。",
        "",
        "| 变体 | test 宏平均 R@1 | test 宏平均 R@5 | test 宏平均 R@10 | ΔR@1 vs full | test struct→image R@1 | test image→struct R@1 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, data in report["variants"].items():
        s = data["summary"]
        lines.append(
            f"| {name} | {s['test_macro_recall@1']:.3f} | {s['test_macro_recall@5']:.3f} | "
            f"{s['test_macro_recall@10']:.3f} | {s['delta_test_macro_recall@1_vs_full']:+.3f} | "
            f"{s['test_structure_image_recall@1']:.3f} | {s['test_image_structure_recall@1']:.3f} |"
        )
    lines += [
        "",
        "宏平均 = 六个方向的等权平均（structure↔image、structure↔description、structure↔name），test 仅 3 个实体。",
        "完整方向级指标在 JSON 的 `variants.*.test.directions`；local constraints 的移除与 `without_local_constraints` 对应。",
        "反应对齐是辅助 loss（共享图编码器上的反应物+条件→产物 InfoNCE），只由 full 等启用；困难负例 margin 仅用于跨模态实体匹配，不用于 same-scaffold 相关性标签。",
        "",
    ]
    args.report.with_suffix(".md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
