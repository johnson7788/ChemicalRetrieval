#!/usr/bin/env python3
"""Same-scaffold supervised contrastive fine-tuning of the 100k GINE encoder."""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from chemretrieval.encoders.graph import (
    GraphEncoderConfig,
    GraphFeaturizer,
    MolecularGraphEncoder,
    collate_graphs,
)
from chemretrieval.retrieval.metrics import bootstrap_ci
from chemretrieval.schema import MoleculeEntity
from chemretrieval.training.multitask import supervised_contrastive_loss
from chemretrieval.training.pretrain import embed_graphs, seed_everything

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_scale_graph import evaluate_embedding_split  # noqa: E402


def _load_graphs(entities):
    return GraphFeaturizer().featurize_entities(entities)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope", default="entity_level", choices=["entity_level", "scaffold_level"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--init", default="pretrained", choices=["pretrained", "random"])
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--anchors", type=int, default=256)
    parser.add_argument("--temperature", type=float, default=0.1)
    parser.add_argument("--sampling", default="group", choices=["group", "anchor"])
    parser.add_argument("--out", type=Path, default=Path("artifacts/scale_gine_super"))
    parser.add_argument("--report", type=Path, default=Path("reports/scale_gine_super.json"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    entities = [MoleculeEntity.from_dict(json.loads(l)) for l in Path("data/pubchem_100k/entities.jsonl").open()]
    ids = [e.entity_id for e in entities]
    idx = {e: i for i, e in enumerate(ids)}
    splits = json.loads(Path("data/pubchem_100k/splits.json").read_text())
    sc = splits["scaffold_by_entity"]
    code = {s: i for i, s in enumerate(sorted(set(sc.values())))}
    labels = np.array([code[sc[e]] for e in ids], dtype=np.int64)
    sp = splits["entity_split" if args.scope == "entity_level" else "scaffold_split"]
    train_idx = np.array([idx[e] for e in sp["train"]], dtype=np.int64)
    val_idx = np.array([idx[e] for e in sp["val"]], dtype=np.int64)

    groups = defaultdict(list)
    for i in train_idx:
        groups[int(labels[i])].append(int(i))
    groups = {k: v for k, v in groups.items() if len(v) >= 2}
    group_list = list(groups.items())
    index_to_group = {i: g for g, members in groups.items() for i in members}
    flat = list(index_to_group)
    n_anchor_pool = sum(len(v) for v in groups.values())
    print(
        f"{args.scope}: groups>=2 {len(groups)}, examples {n_anchor_pool}, train {len(train_idx)}"
    )

    seed_everything(args.seed)
    model = MolecularGraphEncoder(GraphEncoderConfig())
    if args.init == "pretrained":
        ck = torch.load(f"artifacts/scale_graph/{args.scope}_seed{args.seed}.pt", map_location="cpu", weights_only=False)
        model.load_state_dict(ck["state_dict"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    rng = random.Random(args.seed + 1024)
    steps_per_epoch = max(1, n_anchor_pool // (args.anchors * 2))
    print("steps per epoch", steps_per_epoch, flush=True)

    graphs = _load_graphs(entities)
    print("featurized", round(time.time() - t0, 1), flush=True)
    history = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        losses = []
        epoch_start = time.time()
        for step in range(steps_per_epoch):
            if args.sampling == "group":
                chosen = [group_list[rng.randrange(len(group_list))] for _ in range(args.anchors)]
            else:
                # anchor-uniform sampling; giant scaffold classes dominate
                chosen = []
                for _ in range(args.anchors):
                    ci = rng.choice(flat)
                    cls = index_to_group[ci]
                    chosen.append((cls, groups[cls]))
            anchors, positives = [], []
            for cls, members in chosen:
                a = rng.choice(members)
                p = rng.choice(members)
                while p == a and len(members) > 1:
                    p = rng.choice(members)
                anchors.append(a)
                positives.append(p)
            idxs = anchors + positives
            part = [graphs[i] for i in idxs]
            batch = collate_graphs(part)
            z = model(batch)["mol_embedding"]
            y = torch.tensor(labels[idxs], dtype=torch.long)
            loss = supervised_contrastive_loss(z, y, temperature=args.temperature)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            losses.append(float(loss.detach()))
        row = {"epoch": epoch, "loss": float(np.mean(losses)), "seconds": round(time.time() - epoch_start, 1)}
        history.append(row)
        print(json.dumps(row), flush=True)

    # validation only (test reserved for after a frozen config choice)
    zval = embed_graphs(model, graphs, batch_size=512).detach().cpu().numpy()
    ev = evaluate_embedding_split(args.scope, val_idx, labels, zval)
    print("VAL", {k: ev[k] for k in ("eligible_query_count", "hit@1", "hit@5", "hit@10", "mrr@10")})

    ckpt = args.out / f"{args.scope}_{args.init}_seed{args.seed}_e{args.epochs}_lr{args.lr}_T{args.temperature}.pt"
    torch.save({"model_config": model.config.to_dict(), "state_dict": model.state_dict(), "args": vars(args)}, ckpt)
    report = {
        "name": "scale-gine-supervised-v1",
        "args": vars(args) | {"out": str(args.out), "report": str(args.report)},
        "train": {"groups_ge2": len(groups), "examples_in_groups_ge2": n_anchor_pool,
                  "steps_per_epoch": steps_per_epoch, "history": history},
        "val": ev,
        "checkpoint": str(ckpt),
    }
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print("wrote", args.report)


if __name__ == "__main__":
    main()
