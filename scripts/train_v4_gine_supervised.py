#!/usr/bin/env python3
"""V4 from-scratch GINE+SupCon supervised fine-tuning for scaffold_split_v4."""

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

from chemretrieval.encoders.graph import GraphEncoderConfig, GraphFeaturizer, MolecularGraphEncoder, collate_graphs
from chemretrieval.schema import MoleculeEntity
from chemretrieval.training.multitask import supervised_contrastive_loss
from chemretrieval.training.pretrain import embed_graphs, seed_everything

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_scale_graph import evaluate_embedding_split  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--anchors", type=int, default=256)
    ap.add_argument("--temperature", type=float, default=.1)
    ap.add_argument("--out", type=Path, default=Path("artifacts/v4_gine_super"))
    ap.add_argument("--report", type=Path, default=None)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True); t0 = time.time()
    ents = [MoleculeEntity.from_dict(json.loads(l)) for l in Path("data/pubchem_100k/entities.jsonl").open()]
    ids = [e.entity_id for e in ents]; idx = {e: i for i, e in enumerate(ids)}
    v4 = json.loads(Path("data/pubchem_100k/splits_v4.json").read_text())
    sp = v4["scaffold_split_v4"]; sc = v4["scaffold_by_entity"]
    code = {s: i for i, s in enumerate(sorted(set(sc.values())))}
    labels = np.array([code[sc[e]] for e in ids], dtype=np.int64)
    train_idx = np.array([idx[e] for e in sp["train"]], dtype=np.int64)
    val_idx = np.array([idx[e] for e in sp["val"]], dtype=np.int64)
    groups = defaultdict(list)
    for i in train_idx: groups[int(labels[i])].append(int(i))
    groups = {k: v for k, v in groups.items() if len(v) >= 2}
    group_list = list(groups.items()); n_pool = sum(len(v) for v in groups.values())
    steps = max(1, n_pool // (args.anchors * 2)); rng = random.Random(args.seed + 1024)
    print("groups", len(groups), "pool", n_pool, "steps", steps, flush=True)
    graphs = GraphFeaturizer().featurize_entities(ents)
    ck = torch.load(f"artifacts/v4_gine_pretrain/v4_scaffold_seed{args.seed}.pt", map_location="cpu", weights_only=False)
    model = MolecularGraphEncoder(GraphEncoderConfig())
    model.load_state_dict(ck["state_dict"])
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    history = []
    for ep in range(1, args.epochs + 1):
        model.train(); losses = []; es = time.time()
        for _ in range(steps):
            chosen = [group_list[rng.randrange(len(group_list))] for _ in range(args.anchors)]
            anchors, positives = [], []
            for cls, members in chosen:
                a = rng.choice(members); p = rng.choice(members)
                while p == a and len(members) > 1: p = rng.choice(members)
                anchors.append(a); positives.append(p)
            bidx = anchors + positives
            z = model(collate_graphs([graphs[i] for i in bidx]))["mol_embedding"]
            loss = supervised_contrastive_loss(z, torch.tensor(labels[bidx]), temperature=args.temperature)
            opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0); opt.step()
            losses.append(float(loss.detach()))
        history.append({"epoch": ep, "loss": float(np.mean(losses)), "seconds": round(time.time() - es, 1)})
        print(history[-1], flush=True)
    zval = embed_graphs(model, graphs, batch_size=512).detach().cpu().numpy()
    ev = evaluate_embedding_split("v4_scaffold_val", val_idx, labels, zval)
    print("VAL", {k: ev[k] for k in ("eligible_query_count", "hit@1", "hit@5", "hit@10", "mrr@10")}, flush=True)
    outp = args.out / f"v4_scaffold_pretrained_seed{args.seed}_e{args.epochs}.pt"
    torch.save({"model_config": model.config.to_dict(), "state_dict": model.state_dict()}, outp)
    report = {"name": "v4-gine-supervised-val-v1", "seed": args.seed, "epochs": args.epochs,
              "train": {"groups_ge2": len(groups), "steps_per_epoch": steps, "history": history},
              "val": ev, "checkpoint": str(outp)}
    rp = args.report or Path(f"reports/v4_gine_super_val_seed{args.seed}.json")
    rp.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print("wrote", rp)


if __name__ == "__main__":
    main()
