#!/usr/bin/env python3
"""Neighbor-aware hard-positive InfoNCE for Tanimoto-threshold retrieval."""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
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
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--anchors", type=int, default=256)
    ap.add_argument("--threshold", type=float, default=.7)
    ap.add_argument("--scale", type=float, default=20.0)
    ap.add_argument("--sup-weight", type=float, default=.5)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--init", default="artifacts/scale_gine_super/entity_level_pretrained_seed42_e5_lr0.0003_T0.1.pt")
    ap.add_argument("--report", required=True)
    ap.add_argument("--out", type=Path, default=Path("artifacts/scale_gine_hardpos"))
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
    nb = np.load(".data_cache/tanimoto_train_top10.npz")
    top_idx, top_val = nb["indices"], nb["values"]
    anchors_ok = np.flatnonzero(top_val[:, 0] >= args.threshold)
    if len(anchors_ok) < args.anchors:
        raise SystemExit("not enough anchors")
    print("anchors_ok", len(anchors_ok), flush=True)

    graphs = GraphFeaturizer().featurize_entities(ents)
    fp = MorganEncoder().encode_entities(ents).astype(np.float32)
    fsum = fp.sum(1)
    ck = torch.load(args.init, map_location="cpu", weights_only=False)
    model = MolecularGraphEncoder(GraphEncoderConfig(**ck["model_config"]))
    model.load_state_dict(ck["state_dict"])
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    seed_everything(args.seed); rng = random.Random(args.seed + 777)
    print("ready", round(time.time() - t0, 1), flush=True)

    hist = []
    steps = len(anchors_ok) // args.anchors
    for ep in range(args.epochs):
        model.train()
        ls, lsup = [], []
        t_ep = time.time()
        for step in range(steps):
            pick = rng.sample(range(len(anchors_ok)), args.anchors)
            apos = anchors_ok[np.array(pick)]
            pos_locs = []
            for a in apos:
                valid = np.flatnonzero(top_val[a] >= args.threshold)
                if len(valid) == 0:
                    pos_locs.append(int(top_idx[a, 0]))
                else:
                    pos_locs.append(int(top_idx[a, rng.choice(valid)]))
            batch_locs = np.concatenate([apos, np.array(pos_locs)])
            bidx = train_idx[batch_locs]
            z = model(collate_graphs([graphs[i] for i in bidx]))["mol_embedding"]
            fb = fp[bidx]
            inter = fb @ fb.T
            union = fsum[bidx, None] + fsum[bidx][None, :] - inter
            tgt = torch.from_numpy(np.divide(inter, union, out=np.zeros_like(inter), where=union > 0))
            pos = tgt >= args.threshold
            pos.fill_diagonal_(False)
            logits = z @ z.T * args.scale
            logits = logits.masked_fill(torch.eye(len(bidx), dtype=torch.bool), float("-inf"))
            den = torch.logsumexp(logits, dim=1)
            num = torch.logsumexp(logits.masked_fill(~pos, float("-inf")), dim=1)
            ok = pos.any(1)
            l_th = (den - num)[ok].mean()
            l_sc = supervised_contrastive_loss(z, torch.from_numpy(labels[bidx]), temperature=0.1)
            loss = l_th + args.sup_weight * l_sc
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0); opt.step()
            ls.append(float(l_th.detach())); lsup.append(float(l_sc.detach()))
        hist.append({"epoch": ep + 1, "threshold_loss": float(np.mean(ls)), "supcon_loss": float(np.mean(lsup)),
                     "seconds": round(time.time() - t_ep, 1)})
        print(hist[-1], flush=True)

    zval = embed_graphs(model, graphs, batch_size=512).detach().cpu().numpy()
    same = evaluate_embedding_split("entity_val_hardpos", val_idx, labels, zval)
    tt = threshold_hits(qval, lambda st, en: zval[qval[st:en]] @ zval.T, fp[qval], fsum[qval], fp, fsum, thresholds=(0.7, 0.8))[0]
    print("VAL same", same["hit@1"], "tani.7", {k: round(float(v.mean()), 4) for k, v in tt["0.7"].items()}, flush=True)
    ckpt = args.out / f"entity_level_seed{args.seed}_e{args.epochs}_sup{args.sup_weight}_scale{args.scale}.pt"
    torch.save({"model_config": model.config.to_dict(), "state_dict": model.state_dict()}, ckpt)
    out = {"args": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}, "history": hist,
           "val_same_scaffold": {k: same[k] for k in ("hit@1", "hit@5", "hit@10", "mrr@10")},
           "val_tanimoto_threshold": {t: {k: round(float(v.mean()), 4) for k, v in d.items()} for t, d in tt.items()},
           "checkpoint": str(ckpt)}
    Path(args.report).write_text(json.dumps(out, indent=2) + "\n")
    print("wrote", args.report)


if __name__ == "__main__":
    main()
