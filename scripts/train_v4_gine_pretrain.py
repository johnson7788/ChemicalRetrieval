#!/usr/bin/env python3
"""Train V4 GINE masked pretraining from scratch on scaffold_split_v4.train (val only)."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from chemretrieval.encoders.graph import GraphFeaturizer
from chemretrieval.schema import MoleculeEntity
from chemretrieval.training.pretrain import MaskedPretrainConfig, embed_graphs, pretrain_graph_encoder

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_scale_graph import evaluate_embedding_split  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--out", type=Path, default=Path("artifacts/v4_gine_pretrain"))
    ap.add_argument("--report", type=Path, default=None)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    ents = [MoleculeEntity.from_dict(json.loads(l)) for l in Path("data/pubchem_100k/entities.jsonl").open()]
    ids = [e.entity_id for e in ents]; idx = {e: i for i, e in enumerate(ids)}
    v4 = json.loads(Path("data/pubchem_100k/splits_v4.json").read_text())
    sp = v4["scaffold_split_v4"]
    sc = v4["scaffold_by_entity"]; code = {s: i for i, s in enumerate(sorted(set(sc.values())))}
    labels = np.array([code[sc[e]] for e in ids], dtype=np.int32)
    train_idx = np.array([idx[e] for e in sp["train"]], dtype=np.int64)
    val_idx = np.array([idx[e] for e in sp["val"]], dtype=np.int64)
    graphs = GraphFeaturizer().featurize_entities(ents)
    train_graphs = [graphs[i] for i in train_idx]
    print("featurized", round(time.time() - t0, 1), flush=True)
    cfg = MaskedPretrainConfig(epochs=args.epochs, batch_size=args.batch_size, lr=1e-3,
                               weight_decay=1e-4, seed=args.seed, device="cpu")
    ck = args.out / f"v4_scaffold_seed{args.seed}.pt"
    hp = args.out / f"v4_scaffold_seed{args.seed}_history.json"
    model, history = pretrain_graph_encoder(train_graphs, config=cfg, checkpoint_path=ck, history_path=hp, verbose=False)
    z = embed_graphs(model, graphs, batch_size=512).detach().cpu().numpy()
    ev = evaluate_embedding_split("v4_scaffold_val", val_idx, labels, z)
    print("VAL", {k: ev[k] for k in ("eligible_query_count", "hit@1", "hit@5", "hit@10", "mrr@10")}, flush=True)
    report = {"name": "v4-gine-pretrain-val-v1", "seed": args.seed, "epochs": args.epochs,
              "train_seconds": round(time.time() - t0, 1), "final_loss": history[-1]["loss"],
              "val": ev, "checkpoint": str(ck), "val_manifest_expected": 7791}
    rp = args.report or Path(f"reports/v4_gine_pretrain_val_seed{args.seed}.json")
    rp.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print("wrote", rp)


if __name__ == "__main__":
    main()
