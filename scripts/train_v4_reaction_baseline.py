#!/usr/bin/env python3
"""A4 reaction-specific baseline on the V4-isolated ORD reaction split."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from chemretrieval.encoders.graph import GraphEncoderConfig, MolecularGraphEncoder
from chemretrieval.encoders.reaction import ReactionEncoderConfig, ReactionMatchingModel
from chemretrieval.reaction_data import load_reaction_seed
from chemretrieval.training.reaction_matching import (
    ReactionMatchingConfig,
    _representatives,
    reaction_metrics,
    train_reaction_matching,
)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--init", type=Path, default=None)
    args = ap.parse_args()
    seed = load_reaction_seed("data/reactions/ord_50k", featurize=True)
    split = json.loads(Path("data/reactions/ord_50k/splits_v4.json").read_text())["reaction_id"]
    seed.splits = {k: split[k] for k in ("train", "val", "test")}
    train_records = seed.reactions_for_split("train")
    reps = _representatives(train_records, True)
    print("train", len(train_records), "reps", len(reps), "products", len({r.products[0] for r in train_records}), flush=True)
    ck = torch.load("artifacts/v4_gine_super/v4_scaffold_pretrained_seed42_e5.pt", map_location="cpu", weights_only=False)
    gcfg = GraphEncoderConfig(**ck["model_config"])
    graph = MolecularGraphEncoder(gcfg); graph.load_state_dict(ck["state_dict"])
    rc = ReactionEncoderConfig(graph_hidden_dim=64, condition_dim=512, condition_hidden_dim=96, output_dim=64)
    model = ReactionMatchingModel(graph, rc)
    if args.init is not None:
        model.load_state_dict(torch.load(args.init, map_location="cpu", weights_only=False)["state_dict"])
    cfg = ReactionMatchingConfig(epochs=args.epochs, seed=42)
    out = Path("artifacts/v4_reaction_baseline"); out.mkdir(parents=True, exist_ok=True)
    ckpt = out / "reaction_seed42.pt"
    hist = train_reaction_matching(seed, model, config=cfg, checkpoint_path=ckpt, verbose=True)
    val = reaction_metrics(model, seed, "val"); test = reaction_metrics(model, seed, "test")
    report = {
        "name": "v4-reaction-specific-baseline-v1", "seed": 42, "epochs": args.epochs,
        "dataset": {"n_train_reactions": len(train_records), "n_train_representatives": len(reps),
                    "n_train_unique_products": len({r.products[0] for r in train_records}),
                    "n_val": len(split["val"]), "n_test": len(split["test"])},
        "val": {k: val[k] for k in ("n_reactions", "n_unique_products", "gallery_size", "recall@1", "recall@5", "recall@10", "mrr")},
        "test": {k: test[k] for k in ("n_reactions", "n_unique_products", "gallery_size", "recall@1", "recall@5", "recall@10", "mrr")},
        "chance_top1": round(1 / val["gallery_size"], 6),
        "checkpoint": str(ckpt), "history": hist,
    }
    Path("reports/v4_reaction_baseline.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print({k: report[k] for k in ("val", "test")})


if __name__ == "__main__":
    main()
