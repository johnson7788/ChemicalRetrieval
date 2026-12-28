#!/usr/bin/env python3
"""Train ChemRetrievalFM (single checkpoint) on all tasks for entity/scaffold splits."""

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
    collate_graphs,
    num_parameters,
)
from chemretrieval.encoders.multimodal import MultimodalConfig
from chemretrieval.knowledge import KnowledgeStore
from chemretrieval.reaction_data import load_reaction_seed
from chemretrieval.training.alignment import build_alignment_data
from chemretrieval.training.multitask import build_multitask_data
from chemretrieval.training.pretrain import seed_everything
from chemretrieval.training.reaction_matching import _context_tensors, _representatives
from chemretrieval.training.structure_constraints import structural_attribute_targets
from chemretrieval.training.unified import (
    ChemRetrievalFM,
    UnifiedConfig,
    evaluate_unified,
    save_unified_checkpoint,
    unified_loss,
)

def _mean_std(vals):
    arr = np.asarray([v for v in vals if v is not None], dtype=float)
    if not len(arr):
        return None, None
    return round(float(arr.mean()), 6), round(float(arr.std()), 6)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/sample"))
    parser.add_argument("--reactions", type=Path, default=Path("data/reactions/ord_seed"))
    parser.add_argument("--out", type=Path, default=Path("artifacts/chemretrieval_fm"))
    parser.add_argument("--report", type=Path, default=Path("reports/chemretrieval_fm.json"))
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--seeds", default="42,43,44")
    parser.add_argument(
        "--protocols", default="entity_level,scaffold_level"
    )
    parser.add_argument(
        "--warm-start",
        action="store_true",
        help="start backbone from the existing aligned MultimodalChemModel checkpoint",
    )
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    seeds = [int(x) for x in args.seeds.split(",") if x.strip()]
    requested_protocols = [x.strip() for x in args.protocols.split(",") if x.strip()]

    ds = Dataset.load(args.data)
    store = KnowledgeStore.load(args.data / "knowledge.json")
    splits = json.loads((args.data / "splits.json").read_text(encoding="utf-8"))
    ids = [e.entity_id for e in ds.entities]
    idx_of = {eid: i for i, eid in enumerate(ids)}
    mt = build_multitask_data(ds, store)

    reaction_seed = load_reaction_seed(args.reactions)
    r_records = _representatives(reaction_seed.reactions_for_split("train"), True)
    r_idx, r_batch, r_cond = _context_tensors(reaction_seed, r_records)
    reaction_batch = {
        "graph_batch": collate_graphs(reaction_seed.graphs),
        "reactant_idx": r_idx,
        "reactant_batch": r_batch,
        "conditions": r_cond,
        "product_idx": torch.tensor(
            [reaction_seed.graph_index[r.products[0]] for r in r_records],
            dtype=torch.long,
        ),
    }
    gallery_alignment = build_alignment_data(ds, args.data, ids, scaffold_vocab={})

    protocols = {
        "entity_level": {
            "split": splits["entity_split"],
            "graph_checkpoint": Path("artifacts/graph_pretrain/graph.pt"),
        },
        "scaffold_level": {
            "split": splits["scaffold_split"],
            "graph_checkpoint": Path("artifacts/scaffold_holdout/graph.pt"),
        },
    }
    report = {
        "name": "chemretrieval-fm-v1",
        "epochs": args.epochs,
        "seeds": seeds,
        "warm_start": args.warm_start,
        "architecture": "ChemRetrievalFM(MultimodalChemModel) + attribute + reaction context encoder",
        "protocols": {},
        "notes": [
            "One checkpoint per run contains structure/image/text/knowledge/reaction heads; no separate per-task checkpoint is loaded during evaluation.",
            "entity_level: trained on entity_split.train; scaffold_level: trained on scaffold_split.train using the scaffold-holdout pretrained graph encoder.",
            "Metrics are descriptive: entity test=3, scaffold test=4 queries; no statistical claim.",
        ],
    }

    for protocol_name in requested_protocols:
        protocol = protocols[protocol_name]
        split = protocol["split"]
        graph_ckpt = torch.load(protocol["graph_checkpoint"], map_location="cpu", weights_only=False)
        graph_config = GraphEncoderConfig(**graph_ckpt["model_config"])
        train_ids, val_ids, test_ids = split["train"], split["val"], split["test"]
        train_alignment = build_alignment_data(ds, args.data, train_ids, scaffold_vocab={})
        val_alignment = build_alignment_data(ds, args.data, val_ids, scaffold_vocab={})
        test_alignment = build_alignment_data(ds, args.data, test_ids, scaffold_vocab={})
        train_idx = [idx_of[eid] for eid in train_ids]
        val_idx = [idx_of[eid] for eid in val_ids]
        test_idx = [idx_of[eid] for eid in test_ids]
        train_attr = structural_attribute_targets(train_alignment.graphs)
        train_knowledge = mt.knowledge_features[train_idx]
        train_labels = mt.scaffold_labels[train_idx]
        runs = []
        for seed in seeds:
            seed_everything(seed)
            graph_encoder = MolecularGraphEncoder(graph_config)
            graph_encoder.load_state_dict(graph_ckpt["state_dict"])
            model = ChemRetrievalFM(
                graph_encoder,
                MultimodalConfig(encoder_dim=graph_config.hidden_dim),
            )
            if args.warm_start:
                warm_path = {
                    "entity_level": Path("artifacts/alignment/whole_molecule_only.pt"),
                    "scaffold_level": Path("artifacts/scaffold_holdout/alignment.pt"),
                }[protocol_name]
                warm = torch.load(warm_path, map_location="cpu", weights_only=False)
                incompatible = model.load_state_dict(warm["state_dict"], strict=False)
                if incompatible.unexpected_keys:
                    raise RuntimeError(
                        f"unexpected warm-start keys: {incompatible.unexpected_keys[:5]}"
                    )
                print(
                    f"[{protocol_name} seed={seed}] warm-start from {warm_path}; "
                    f"new params={len(incompatible.missing_keys)}"
                )
            config = UnifiedConfig(epochs=args.epochs, seed=seed)
            optimizer = torch.optim.AdamW(
                model.parameters(), lr=config.lr, weight_decay=config.weight_decay
            )
            history = []
            for epoch in range(1, args.epochs + 1):
                model.train()
                optimizer.zero_grad(set_to_none=True)
                loss, parts = unified_loss(
                    model,
                    train_alignment,
                    attribute_targets=train_attr,
                    knowledge_features=train_knowledge,
                    scaffold_labels=train_labels,
                    reaction_batch=reaction_batch,
                    config=config,
                )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                optimizer.step()
                history.append({"epoch": epoch, **parts})
                if epoch == 1 or epoch % 50 == 0 or epoch == args.epochs:
                    print(
                        f"[{protocol_name} seed={seed}] epoch {epoch:03d} "
                        f"loss={parts['loss']:.3f} cross={parts['cross_modal']:.3f} "
                        f"sim={parts['similarity']:.3f} attr={parts['attribute']:.3f} "
                        f"know={parts['knowledge']:.3f} reac={parts['reaction']:.3f}"
                    )
            ev = evaluate_unified(
                model,
                mt,
                test_alignment,
                val_alignment,
                gallery_alignment,
                reaction_seed,
                test_indices=test_idx,
                val_indices=val_idx,
            )
            ckpt_path = args.out / f"{protocol_name}_seed{seed}.pt"
            save_unified_checkpoint(
                ckpt_path,
                model,
                config,
                extra={"protocol": protocol_name, "seed": seed},
            )
            cm = ev["cross_modal"]["test"]["directions"]
            cm_macro_r1 = round(float(np.mean([v["recall@1"] for v in cm.values()])), 6)
            cm_macro_r5 = round(float(np.mean([v["recall@5"] for v in cm.values()])), 6)
            t = ev["similarity_and_attributes_and_knowledge"]["test"]
            run = {
                "seed": seed,
                "checkpoint": str(ckpt_path),
                "final_loss": history[-1]["loss"],
                "summary": {
                    "cross_modal_test_macro_r1": cm_macro_r1,
                    "cross_modal_test_macro_r5": cm_macro_r5,
                    "cross_modal_test_structure_image_r1": cm["structure->image"]["recall@1"],
                    "cross_modal_test_image_structure_r1": cm["image->structure"]["recall@1"],
                    "similarity_test_recall@10": t["similarity_retrieval"]["recall@10"],
                    "attribute_test_fg_f1": t["local_structure"]["functional_group_f1"],
                    "knowledge_test_recall@1": t["knowledge_retrieval"]["recall@1"],
                    "knowledge_test_recall@5": t["knowledge_retrieval"]["recall@5"],
                    "reaction_test_recall@1": ev["reaction"]["test"]["recall@1"],
                    "reaction_test_recall@5": ev["reaction"]["test"]["recall@5"],
                    "product_to_reaction_test_recall@1": ev["reaction"]["product_to_reaction_test"]["recall@1"],
                },
                "eval": ev,
                "history_last": history[-1],
            }
            runs.append(run)
            print(f"[{protocol_name} seed={seed}] {run['summary']}")
        metric_names = list(runs[0]["summary"].keys())
        mean_std = {
            k: _mean_std([r["summary"][k] for r in runs])
            for k in metric_names
        }
        report["protocols"][protocol_name] = {
            "split_sizes": {k: len(v) for k, v in split.items()},
            "n_parameters": num_parameters(model),
            "runs": runs,
            "mean_std": mean_std,
        }

    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    lines = [
        "# ChemRetrieval-FM 统一单一 checkpoint（P1）",
        "",
        f"每个 run 一个 checkpoint（含结构/图像/文本/知识/反应能力），{args.epochs} epoch × 3 seeds；"
        "entity-level 与 scaffold-level 分开训练。",
        "",
        "| 协议 | cross-modal test 宏 R@1 | struct→image R@1 | image→struct R@1 | 相似 R@10 | attr F1 | knowledge R@1 | reaction R@1 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for protocol_name, p in report["protocols"].items():
        ms = p["mean_std"]
        lines.append(
            f"| {protocol_name} | {ms['cross_modal_test_macro_r1'][0]:.3f} | "
            f"{ms['cross_modal_test_structure_image_r1'][0]:.3f} | "
            f"{ms['cross_modal_test_image_structure_r1'][0]:.3f} | "
            f"{ms['similarity_test_recall@10'][0]:.3f} | "
            f"{ms['attribute_test_fg_f1'][0]:.3f} | "
            f"{ms['knowledge_test_recall@1'][0]:.3f} | "
            f"{ms['reaction_test_recall@1'][0]:.3f} |"
        )
    lines += [
        "",
        "all-24 指标包含训练查询，不能作泛化证据；完整各 seed、逐方向与失败样例见 JSON。",
        "同一 checkpoint 可统一加载执行各任务；这回答“统一性”，不保证性能优于专用模型。",
        "",
    ]
    args.report.with_suffix(".md").write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {args.report}")


if __name__ == "__main__":
    main()
