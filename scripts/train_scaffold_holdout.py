#!/usr/bin/env python3
"""Train a same-recipe unified model on scaffold_split.train only (unseen-scaffold)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from chemretrieval.dataset import Dataset
from chemretrieval.encoders.graph import GraphFeaturizer, GraphEncoderConfig
from chemretrieval.encoders.multimodal import MultimodalChemModel, MultimodalConfig
from chemretrieval.training.alignment import (
    AlignmentConfig,
    build_alignment_data,
    save_alignment_checkpoint,
    train_alignment,
)
from chemretrieval.training.pretrain import (
    MaskedPretrainConfig,
    pretrain_graph_encoder,
    seed_everything,
)
from chemretrieval.training.structure_constraints import fit_scaffold_vocab


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/sample"))
    parser.add_argument("--out", type=Path, default=Path("artifacts/scaffold_holdout"))
    parser.add_argument("--epochs-graph", type=int, default=60)
    parser.add_argument("--epochs-align", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    ds = Dataset.load(args.data)
    split = json.loads((args.data / "splits.json").read_text(encoding="utf-8"))["scaffold_split"]
    args.out.mkdir(parents=True, exist_ok=True)
    by_id = ds.entity_by_id()
    train_ids = split["train"]
    train_entities = [by_id[i] for i in train_ids]
    train_graphs = GraphFeaturizer().featurize_entities(train_entities)

    seed_everything(args.seed)
    graph_config = GraphEncoderConfig(hidden_dim=64, num_layers=2, dropout=0.1)
    gmodel, ghistory = pretrain_graph_encoder(
        train_graphs,
        config=MaskedPretrainConfig(epochs=args.epochs_graph, batch_size=22, seed=args.seed),
        model_config=graph_config,
        checkpoint_path=args.out / "graph.pt",
        history_path=args.out / "graph_history.json",
        verbose=False,
    )
    train_vocab = fit_scaffold_vocab(train_graphs)
    train_data = build_alignment_data(
        ds, args.data, train_ids, scaffold_vocab=train_vocab
    )
    seed_everything(args.seed)
    model = MultimodalChemModel(gmodel, MultimodalConfig(encoder_dim=graph_config.hidden_dim))
    align_config = AlignmentConfig(
        epochs=args.epochs_align, seed=args.seed, use_constraints=False
    )
    ahistory = train_alignment(
        train_data, model, config=align_config, verbose=True
    )
    save_alignment_checkpoint(
        args.out / "alignment.pt",
        model,
        align_config,
        scaffold_vocab=train_vocab,
        extra={"variant": "scaffold_holdout_whole_molecule_only", "seed": args.seed},
    )
    report = {
        "name": "scaffold-holdout-training",
        "scaffold_split_sizes": {k: len(v) for k, v in split.items()},
        "graph_epochs": args.epochs_graph,
        "alignment_epochs": args.epochs_align,
        "seed": args.seed,
        "graph_final_loss": ghistory[-1]["loss"],
        "alignment_final_loss": ahistory[-1]["loss"],
        "graph_checkpoint": str(args.out / "graph.pt"),
        "alignment_checkpoint": str(args.out / "alignment.pt"),
        "notes": [
            "Trained from random initialization using scaffold_split.train only.",
            "scaffold_split.val is not used for selection; no tuning on test.",
            "scaffold_split.test contains xanthines whose Murcko scaffold is absent from train.",
        ],
    }
    report_path = args.out / "training_report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
