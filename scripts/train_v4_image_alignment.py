#!/usr/bin/env python3
"""B3: structure-image alignment (frozen structure tower vs fine-tuned structure encoder)."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from chemretrieval.encoders.graph import GraphEncoderConfig, GraphFeaturizer, MolecularGraphEncoder, collate_graphs
from chemretrieval.encoders.image import StructureImageEncoder
from chemretrieval.schema import MoleculeEntity
from chemretrieval.training.losses import symmetric_infonce
from chemretrieval.training.pretrain import embed_graphs, seed_everything


def _norm(a):
    a = a.astype(np.float32)
    return a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-12)


def _eval(q_emb, c_emb, m, ids):
    qids = m["query_ids"]; posmap = m["positives"]
    h = {k: np.zeros(len(qids), np.float32) for k in (1, 5, 10)}; rr = np.zeros(len(qids), np.float32)
    for st in range(0, len(qids), 128):
        sim = q_emb[st:st + 128] @ c_emb.T
        top = np.argpartition(-sim, 9, axis=1)[:, :10]
        top = np.take_along_axis(top, np.argsort(-np.take_along_axis(sim, top, 1), 1), 1)
        for i in range(len(top)):
            pos = set(posmap[qids[st + i]]); rel = np.array([ids[t] in pos for t in top[i]])
            for k in (1, 5, 10): h[k][st + i] = rel[:k].any()
            rr[st + i] = (1 / (np.argmax(rel) + 1)) if rel.any() else 0
    return {"hit@1": round(float(h[1].mean()), 4), "hit@5": round(float(h[5].mean()), 4),
            "hit@10": round(float(h[10].mean()), 4), "mrr@10": round(float(rr.mean()), 4), "n": len(qids)}


def _imgs(u8):
    x = torch.from_numpy((np.asarray(u8).astype(np.float32) / 255.0 - .5) / .5)
    return x.unsqueeze(1)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=["frozen", "finetune"], required=True)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--temperature", type=float, default=.07)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", type=Path, default=Path("artifacts/v4_image_alignment"))
    args = ap.parse_args(); args.out.mkdir(parents=True, exist_ok=True); t0 = time.time()
    device = torch.device(args.device)
    ents = [MoleculeEntity.from_dict(json.loads(l)) for l in Path("data/pubchem_100k/entities.jsonl").open()]
    ids = [e.entity_id for e in ents]; idx = {e: i for i, e in enumerate(ids)}
    v4 = json.loads(Path("data/pubchem_100k/splits_v4.json").read_text()); sp = v4["scaffold_split_v4"]
    tr = np.array([idx[e] for e in sp["train"]])
    val = np.array([idx[e] for e in sp["val"]])
    images = np.load(".data_cache/v4_image64_u8.npy", mmap_mode="r")
    graphs = GraphFeaturizer().featurize_entities(ents)
    ck = torch.load("artifacts/v4_gine_super/v4_scaffold_pretrained_seed42_e5.pt", map_location="cpu", weights_only=False)
    gcfg = GraphEncoderConfig(**ck["model_config"])
    structure = MolecularGraphEncoder(gcfg); structure.load_state_dict(ck["state_dict"])
    seed_everything(args.seed)
    img_encoder = StructureImageEncoder(output_dim=64, hidden_dim=96)
    if args.mode == "frozen":
        ck_zs = Path(".data_cache/v4_gine_super_seed42_emb.npy")
        if ck_zs.exists():
            zs = np.load(ck_zs).astype(np.float32)
        else:
            zs = _norm(embed_graphs(structure, graphs, batch_size=512).detach().cpu().numpy())
            np.save(ck_zs, zs)
        params = list(img_encoder.parameters())
        img_encoder = img_encoder.to(device)
    else:
        img_path = args.out / f"frozen_seed{args.seed}.pt"
        img_encoder.load_state_dict(torch.load(img_path, map_location="cpu", weights_only=False)["image_state"])
        params = list(structure.parameters()) + list(img_encoder.parameters())
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=1e-4)
    print("ready", args.mode, "params", sum(p.numel() for p in params), round(time.time() - t0, 1), flush=True)
    hist = []
    for ep in range(args.epochs):
        structure.train() if args.mode == "finetune" else structure.eval()
        img_encoder.train()
        perm = torch.randperm(len(tr)).numpy(); losses = []; es = time.time()
        for st in range(0, len(perm), args.batch_size):
            bi = tr[perm[st:st + args.batch_size]]
            if args.mode == "frozen":
                zs_b = torch.from_numpy(zs[bi]).to(device)
            else:
                zs_b = F.normalize(structure(collate_graphs([graphs[i] for i in bi]))["mol_embedding"], dim=-1)
            zi = F.normalize(img_encoder(_imgs(images[bi]).to(device)), dim=-1)
            loss = symmetric_infonce(zs_b @ zi.T, temperature=args.temperature)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); losses.append(float(loss))
        hist.append({"epoch": ep + 1, "loss": float(np.mean(losses)), "seconds": round(time.time() - es, 1)})
        print(args.mode, hist[-1], flush=True)
    # eval embeddings
    img_encoder.eval()
    with torch.no_grad():
        zi_all = []
        for st in range(0, len(ids), 512):
            zi_all.append(F.normalize(img_encoder(_imgs(images[st:st + 512]).to(device)), dim=-1).cpu().numpy())
        zi_all = _norm(np.concatenate(zi_all, 0))
        if args.mode == "frozen":
            zs_eval = zs
        else:
            structure.eval()
            zs_eval = _norm(embed_graphs(structure, graphs, batch_size=512).detach().cpu().numpy())
    res = {}
    for d, qn, cn in (("structure_to_image", "structure", "image"), ("image_to_structure", "image", "structure")):
        m = json.loads(Path(f"data/eval_v4/{d}_val.json").read_text())
        q = (zs_eval if qn == "structure" else zi_all)[val]
        c = zi_all if cn == "image" else zs_eval
        res[d] = _eval(q, c, m, ids); print(args.mode, d, res[d], flush=True)
    out = args.out / f"{args.mode}_seed{args.seed}.pt"
    torch.save({"structure_config": gcfg.to_dict(), "image_config": {"output_dim": 64, "hidden_dim": 96},
                "structure_state": structure.state_dict(), "image_state": img_encoder.state_dict(),
                "mode": args.mode, "args": vars(args) | {"out": str(args.out)}}, out)
    report = {"name": "v4-image-alignment-val-v1", "mode": args.mode, "seed": args.seed,
              "epochs": args.epochs, "history": hist, "val": res, "checkpoint": str(out)}
    Path(f"reports/v4_image_alignment_val_{args.mode}.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print("wrote", args.mode)


if __name__ == "__main__":
    main()
