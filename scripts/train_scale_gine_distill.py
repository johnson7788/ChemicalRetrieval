#!/usr/bin/env python3
"""Multi-objective GINE: same-scaffold SupCon + Morgan-Tanimoto distillation."""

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
from torch.nn import functional as F

from chemretrieval.encoders.graph import GraphEncoderConfig, GraphFeaturizer, MolecularGraphEncoder, collate_graphs
from chemretrieval.fingerprints import MorganEncoder
from chemretrieval.schema import MoleculeEntity
from chemretrieval.training.multitask import supervised_contrastive_loss
from chemretrieval.training.pretrain import embed_graphs, seed_everything

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_scale_graph import evaluate_embedding_split  # noqa: E402
from evaluate_scale_gine_tanimoto_relevance import threshold_hits  # noqa: E402


def val_tanimoto_hits(z, qi, fp, fsum):
    return threshold_hits(
        qi,
        lambda st, en: z[qi[st:en]] @ z.T,
        fp[qi],
        fsum[qi],
        fp,
        fsum,
        thresholds=(0.7, 0.8),
    )[0]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope", default="entity_level", choices=["entity_level", "scaffold_level"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--distill-weight", type=float, default=0.5)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--anchors", type=int, default=256)
    parser.add_argument("--temperature", type=float, default=0.1)
    parser.add_argument("--init", default="artifacts/scale_gine_super/entity_level_pretrained_seed42_e5_lr0.0003_T0.1.pt")
    parser.add_argument("--out", type=Path, default=Path("artifacts/scale_gine_distill"))
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    ents = [MoleculeEntity.from_dict(json.loads(l)) for l in Path("data/pubchem_100k/entities.jsonl").open()]
    ids = [e.entity_id for e in ents]
    idx = {e: i for i, e in enumerate(ids)}
    splits = json.loads(Path("data/pubchem_100k/splits.json").read_text())
    sc = splits["scaffold_by_entity"]
    code = {s: i for i, s in enumerate(sorted(set(sc.values())))}
    labels = np.array([code[sc[e]] for e in ids], dtype=np.int64)
    sp = splits["entity_split" if args.scope == "entity_level" else "scaffold_split"]
    train_idx = np.array([idx[e] for e in sp["train"]], dtype=np.int64)
    val_idx = np.array([idx[e] for e in sp["val"]], dtype=np.int64)
    counts = np.bincount(labels)
    qval = val_idx[counts[labels[val_idx]] - 1 > 0]

    groups = defaultdict(list)
    for i in train_idx:
        groups[int(labels[i])].append(int(i))
    groups = {k: v for k, v in groups.items() if len(v) >= 2}
    group_list = list(groups.items())
    n_anchor_pool = sum(len(v) for v in groups.values())
    steps_per_epoch = max(1, n_anchor_pool // (args.anchors * 2))

    ck0 = torch.load(args.init, map_location="cpu", weights_only=False)
    model = MolecularGraphEncoder(GraphEncoderConfig(**ck0.get("model_config", {})))
    model.load_state_dict(ck0["state_dict"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    seed_everything(args.seed)
    rng = random.Random(args.seed + 2048)

    boards = {
        "name": "scale-gine-tanimoto-distill-v1",
        "args": vars(args) | {"out": str(args.out), "report": str(args.report)},
    }
    print("featurizing...", flush=True)
    graphs = GraphFeaturizer().featurize_entities(ents)
    morg = MorganEncoder().encode_entities(ents).astype(np.float32)
    msum = morg.sum(1)
    print("ready", round(time.time() - t0, 1), flush=True)

    history = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        t_ep = time.time()
        ls, ld = [], []
        for _ in range(steps_per_epoch):
            chosen = [group_list[rng.randrange(len(group_list))] for _ in range(args.anchors)]
            anchors, positives = [], []
            for cls, members in chosen:
                a = rng.choice(members)
                p = rng.choice(members)
                while p == a and len(members) > 1:
                    p = rng.choice(members)
                anchors.append(a); positives.append(p)
            idxs = anchors + positives
            z = model(collate_graphs([graphs[i] for i in idxs]))["mol_embedding"]
            y = torch.tensor(labels[idxs], dtype=torch.long)
            l_sup = supervised_contrastive_loss(z, y, temperature=args.temperature)
            # random batch for Tanimoto matrix distillation
            ridx = rng.choices(range(len(train_idx)), k=512)
            ridx = train_idx[np.array(ridx)]
            zr = model(collate_graphs([graphs[i] for i in ridx]))["mol_embedding"]
            fr = morg[ridx]
            sr = msum[ridx]
            inter = fr @ fr.T
            union = sr[:, None] + sr[None, :] - inter
            t_target = np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)
            t_target = torch.from_numpy(t_target)
            cos = zr @ zr.T
            l_dist = F.mse_loss(cos, t_target)
            loss = l_sup + args.distill_weight * l_dist
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            ls.append(float(l_sup.detach())); ld.append(float(l_dist.detach()))
        row = {"epoch": epoch, "sup_loss": float(np.mean(ls)), "distill_loss": float(np.mean(ld)),
               "seconds": round(time.time() - t_ep, 1)}
        history.append(row)
        print(json.dumps(row), flush=True)

    zval = embed_graphs(model, graphs, batch_size=512).detach().cpu().numpy()
    vsame = evaluate_embedding_split(args.scope + "_val_distill", val_idx, labels, zval)
    vt = val_tanimoto_hits(zval, qval, morg, msum)
    print("VAL same-scaffold hit1", vsame["hit@1"], "tanimoto .7 hit1", vt["0.7"]["hit@1"], flush=True)
    ck = args.out / f"{args.scope}_seed{args.seed}_w{args.distill_weight}_e{args.epochs}.pt"
    torch.save({"model_config": model.config.to_dict(), "state_dict": model.state_dict(), "args": vars(args)}, ck)
    boards.update({
        "history": history,
        "val_same_scaffold": {k: vsame[k] for k in ("eligible_query_count", "hit@1", "hit@5", "hit@10", "mrr@10")},
        "val_tanimoto_threshold": {t: {k: round(float(v.mean()), 4) for k, v in d.items()} for t, d in vt.items()},
        "checkpoint": str(ck),
    })
    args.report.write_text(json.dumps(boards, ensure_ascii=False, indent=2) + "\n")
    print("wrote", args.report)


if __name__ == "__main__":
    main()
