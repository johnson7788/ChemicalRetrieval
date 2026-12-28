#!/usr/bin/env python3
"""Local substructure supervision: predict 2048 Morgan bits from GINE embeddings."""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from chemretrieval.encoders.graph import GraphEncoderConfig, GraphFeaturizer, MolecularGraphEncoder, collate_graphs
from chemretrieval.fingerprints import MorganEncoder
from chemretrieval.schema import MoleculeEntity
from chemretrieval.training.multitask import supervised_contrastive_loss
from chemretrieval.training.pretrain import embed_graphs, seed_everything

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_scale_graph import evaluate_embedding_split  # noqa: E402
from evaluate_scale_gine_tanimoto_relevance import threshold_hits  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--bit-weight", type=float, default=1.0)
    ap.add_argument("--sup-weight", type=float, default=0.2)
    ap.add_argument("--init", default="artifacts/scale_gine_super/entity_level_pretrained_seed42_e5_lr0.0003_T0.1.pt")
    ap.add_argument("--report", required=True)
    ap.add_argument("--out", type=Path, default=Path("artifacts/scale_gine_bitpred"))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    ents = [MoleculeEntity.from_dict(json.loads(l)) for l in Path("data/pubchem_100k/entities.jsonl").open()]
    ids = [e.entity_id for e in ents]; idx = {e: i for i, e in enumerate(ids)}
    splits = json.loads(Path("data/pubchem_100k/splits.json").read_text())
    sc = splits["scaffold_by_entity"]; code = {s: i for i, s in enumerate(sorted(set(sc.values())))}
    labels = np.array([code[sc[e]] for e in ids])
    counts = np.bincount(labels)
    train_idx = np.array([idx[e] for e in splits["entity_split"]["train"]], dtype=np.int64)
    val_idx = np.array([idx[e] for e in splits["entity_split"]["val"]], dtype=np.int64)
    qval = val_idx[counts[labels[val_idx]] - 1 > 0]
    graphs = GraphFeaturizer().featurize_entities(ents)
    fp = MorganEncoder().encode_entities(ents).astype(np.float32)
    fsum = fp.sum(1)
    ck = torch.load(args.init, map_location="cpu", weights_only=False)
    model = MolecularGraphEncoder(GraphEncoderConfig(**ck["model_config"]))
    model.load_state_dict(ck["state_dict"])
    dim = model.config.hidden_dim
    head = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, 256), nn.GELU(), nn.Linear(256, 2048))
    params = list(model.parameters()) + list(head.parameters())
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=1e-4)
    seed_everything(args.seed); rng = random.Random(args.seed + 999)
    print("ready", round(time.time() - t0, 1), flush=True)
    hist = []
    for ep in range(args.epochs):
        model.train(); head.train()
        lb = []; ls = []
        for step in range(135):
            bi = train_idx[np.array([rng.randrange(len(train_idx)) for _ in range(args.batch_size)])]
            z = model(collate_graphs([graphs[i] for i in bi]))["mol_embedding"]
            logits = head(z)
            bit_loss = F.binary_cross_entropy_with_logits(logits, torch.from_numpy(fp[bi]))
            sup_loss = supervised_contrastive_loss(z, torch.from_numpy(labels[bi]), temperature=0.1)
            loss = args.bit_weight * bit_loss + args.sup_weight * sup_loss
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 5.0); opt.step()
            lb.append(float(bit_loss.detach())); ls.append(float(sup_loss.detach()))
        hist.append({"epoch": ep + 1, "bit_bce": round(float(np.mean(lb)), 4),
                     "supcon": round(float(np.mean(ls)), 4)})
        print(hist[-1], flush=True)

    zval = embed_graphs(model, graphs, batch_size=512).detach().cpu().numpy()
    same = evaluate_embedding_split("entity_val_bitpred", val_idx, labels, zval)
    tt = threshold_hits(qval, lambda st, en: zval[qval[st:en]] @ zval.T, fp[qval], fsum[qval], fp, fsum, thresholds=(0.7, 0.8))[0]
    print("VAL same", same["hit@1"], "tani.7", {k: round(float(v.mean()), 4) for k, v in tt["0.7"].items()}, flush=True)
    ckpt = args.out / f"entity_level_seed{args.seed}_e{args.epochs}.pt"
    torch.save({"model_config": model.config.to_dict(), "state_dict": model.state_dict(),
                "head_state_dict": head.state_dict()}, ckpt)
    out = {"args": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
           "history": hist,
           "val_same_scaffold": {k: same[k] for k in ("hit@1", "hit@5", "hit@10", "mrr@10")},
           "val_tanimoto_threshold": {t: {k: round(float(v.mean()), 4) for k, v in d.items()} for t, d in tt.items()},
           "checkpoint": str(ckpt)}
    Path(args.report).write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
