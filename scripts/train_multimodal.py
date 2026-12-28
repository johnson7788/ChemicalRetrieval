#!/usr/bin/env python3
"""Train whole-molecule alignment and the structure-constrained ablation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from chemretrieval.dataset import Dataset
from chemretrieval.encoders.graph import (
    GraphEncoderConfig,
    GraphFeaturizer,
    MolecularGraphEncoder,
)
from chemretrieval.encoders.multimodal import MultimodalChemModel, MultimodalConfig
from chemretrieval.training.alignment import (
    AlignmentConfig,
    build_alignment_data,
    evaluate_alignment,
    evaluate_alignment_gallery,
    render_alignment_markdown,
    save_alignment_checkpoint,
    train_alignment,
)
from chemretrieval.training.pretrain import seed_everything
from chemretrieval.training.structure_constraints import (
    StructuralConstraintModule,
    fit_scaffold_vocab,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/sample"))
    parser.add_argument("--graph-checkpoint", type=Path, default=Path("artifacts/graph_pretrain/graph.pt"))
    parser.add_argument("--out", type=Path, default=Path("artifacts/alignment"))
    parser.add_argument("--report", type=Path, default=Path("reports/multimodal_alignment.json"))
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    ds = Dataset.load(args.data)
    name_by_id = {e.entity_id: (e.name or e.entity_id) for e in ds.entities}
    splits = json.loads((args.data / "splits.json").read_text(encoding="utf-8"))
    train_ids = splits["entity_split"]["train"]
    val_ids = splits["entity_split"]["val"]
    test_ids = splits["entity_split"]["test"]
    args.out.mkdir(parents=True, exist_ok=True)
    args.report.parent.mkdir(parents=True, exist_ok=True)

    if not args.graph_checkpoint.exists():
        raise SystemExit(
            f"missing graph checkpoint {args.graph_checkpoint}; run scripts/pretrain_graph.py first"
        )
    ckpt = torch.load(args.graph_checkpoint, map_location="cpu", weights_only=False)
    graph_config = GraphEncoderConfig(**ckpt["model_config"])

    # Scaffold vocabulary comes only from the training split.
    train_entities = [e for e in ds.entities if e.entity_id in set(train_ids)]
    train_graphs = GraphFeaturizer().featurize_entities(train_entities)
    scaffold_vocab = fit_scaffold_vocab(train_graphs)
    data_kwargs = dict(scaffold_vocab=scaffold_vocab)
    train_data = build_alignment_data(ds, args.data, train_ids, **data_kwargs)
    val_data = build_alignment_data(ds, args.data, val_ids, **data_kwargs)
    test_data = build_alignment_data(ds, args.data, test_ids, **data_kwargs)
    gallery_data = build_alignment_data(
        ds,
        args.data,
        [e.entity_id for e in ds.entities],
        **data_kwargs,
    )

    variants = {
        "whole_molecule_only": False,
        "with_structural_constraints": True,
    }
    report = {
        "name": "multimodal-alignment-v1",
        "seed": args.seed,
        "epochs": args.epochs,
        "data": {
            "train_entities": len(train_ids),
            "val_entities": len(val_ids),
            "test_entities": len(test_ids),
            "scaffold_vocab_train": scaffold_vocab,
            "text_input_dim": 512,
            "image_size": 64,
        },
        "loss": {
            "infonce_temperature": 0.07,
            "matching_weight": 0.5,
            "pairs": [
                "structure-image",
                "structure-description",
                "structure-name",
                "image-description",
                "image-name",
            ],
        },
        "variants": {},
        "notes": [
            "Train: 22 entities. Validation: 3 entities. Test: 3 entities. Metrics are smoke-level and not a reliable effect-size estimate.",
            "Both variants initialize from the same pretrained graph encoder and the same seed; the only training difference is the structural-constraint module.",
            "Whole-molecule-only checkpoint is retained for downstream ablation.",
            "Reported Recall@1/@5/@10 use a 28-entity candidate gallery and val/test queries only; the correct candidate is the same entity's other modality. The gallery includes training entities, so this is a retrieval-index evaluation, not a closed-world split metric.",
        ],
    }
    for variant_name, use_constraints in variants.items():
        print(f"\n=== training {variant_name} ===")
        seed_everything(args.seed)
        structure_encoder = MolecularGraphEncoder(graph_config)
        structure_encoder.load_state_dict(ckpt["state_dict"])
        model = MultimodalChemModel(structure_encoder, MultimodalConfig(encoder_dim=graph_config.hidden_dim))
        constraint_module = (
            StructuralConstraintModule(
                graph_dim=graph_config.hidden_dim,
                shared_dim=model.embedding_dim,
                n_scaffolds=len(scaffold_vocab),
            )
            if use_constraints
            else None
        )
        config = AlignmentConfig(
            epochs=args.epochs,
            seed=args.seed,
            use_constraints=use_constraints,
        )
        history = train_alignment(
            train_data,
            model,
            config=config,
            constraint_module=constraint_module,
        )
        val_metrics = evaluate_alignment(model, val_data)
        test_metrics = evaluate_alignment(model, test_data)
        val_gallery = evaluate_alignment_gallery(model, val_data, gallery_data)
        test_gallery = evaluate_alignment_gallery(model, test_data, gallery_data)
        for split_result in (val_gallery, test_gallery):
            for direction in split_result["directions"].values():
                for error in direction["errors"]:
                    error["query_name"] = name_by_id.get(
                        error["query_entity_id"], error["query_entity_id"]
                    )
                    error["predicted_name"] = name_by_id.get(
                        error["predicted_entity_id"], error["predicted_entity_id"]
                    )
        checkpoint_path = args.out / f"{variant_name}.pt"
        save_alignment_checkpoint(
            checkpoint_path,
            model,
            config,
            constraint_module=constraint_module,
            scaffold_vocab=scaffold_vocab,
            extra={"variant": variant_name, "epochs": args.epochs},
        )
        report["variants"][variant_name] = {
            "use_constraints": use_constraints,
            "checkpoint": str(checkpoint_path),
            "final_train_loss": history[-1]["loss"],
            "final_components": history[-1],
            "validation_retrieval": val_metrics,
            "test_retrieval": test_metrics,
            "validation_retrieval_gallery28": val_gallery,
            "test_retrieval_gallery28": test_gallery,
        }
        print(f"{variant_name} validation top1:",
              {k: round(v["top1"], 3) for k, v in val_metrics.items()})
    args.report.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    md_path = args.report.with_suffix(".md")
    md_path.write_text(render_alignment_markdown(report), encoding="utf-8")
    print(f"\nwrote {args.report}")


if __name__ == "__main__":
    main()
