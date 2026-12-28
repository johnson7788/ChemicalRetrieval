#!/usr/bin/env python3
"""B4 partial: joint structure-image-name training, optional scaffold SupCon constraint."""

from __future__ import annotations

import argparse
import json
import random
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from chemretrieval.encoders.graph import GraphEncoderConfig, GraphFeaturizer, MolecularGraphEncoder, collate_graphs
from chemretrieval.encoders.image import StructureImageEncoder
from chemretrieval.encoders.text import TextEncoder, featurize_texts
from chemretrieval.schema import MoleculeEntity
from chemretrieval.training.losses import symmetric_infonce
from chemretrieval.training.multitask import supervised_contrastive_loss
from chemretrieval.training.pretrain import embed_graphs, seed_everything


def _norm(a):
    a = a.astype(np.float32)
    return a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-12)


def _imgs(u8):
    return torch.from_numpy((u8.astype(np.float32) / 255.0 - .5) / .5).unsqueeze(1)


def _eval_rank(q, c, qids, posmap, ids):
    h = {k: np.zeros(len(qids), np.float32) for k in (1, 5, 10)}; rr = np.zeros(len(qids), np.float32)
    for st in range(0, len(qids), 128):
        sim = q[st:st+128] @ c.T
        top = np.argpartition(-sim, 9, axis=1)[:, :10]
        top = np.take_along_axis(top, np.argsort(-np.take_along_axis(sim, top, 1), 1), 1)
        for i in range(len(top)):
            rel = np.array([ids[t] in set(posmap[qids[st+i]]) for t in top[i]])
            for k in (1, 5, 10): h[k][st+i] = rel[:k].any()
            rr[st+i] = 1 / (np.argmax(rel) + 1) if rel.any() else 0
    return {"hit@1": round(float(h[1].mean()), 4), "hit@5": round(float(h[5].mean()), 4),
            "hit@10": round(float(h[10].mean()), 4), "mrr@10": round(float(rr.mean()), 4), "n": len(qids)}


def _eval_all(structure, image, text, graphs, images, tf, ents, ids, idx, val):
    structure.eval(); image.eval(); text.eval()
    with torch.no_grad():
        zs = _norm(embed_graphs(structure, graphs, batch_size=512).detach().cpu().numpy())
        zi = [_norm(F.normalize(image(_imgs(np.asarray(images[st:st+512]))), dim=-1).numpy()) for st in range(0, len(ids), 512)]
        zi = _norm(np.concatenate(zi, 0))
        zt = _norm(F.normalize(text(tf), dim=-1).numpy())
    out = {}
    for d in ("structure_to_image", "structure_to_name"):
        m = json.loads(Path(f"data/eval_v4/{d}_val.json").read_text())
        out[d] = _eval_rank(zs[np.array([idx[e] for e in m["query_ids"]])], zi if d.endswith("image") else zt, m["query_ids"], m["positives"], ids)
    for d in ("image_to_structure", "name_to_structure"):
        m = json.loads(Path(f"data/eval_v4/{d}_val.json").read_text())
        out[d] = _eval_rank((zi if d.startswith("image") else zt)[np.array([idx[e] for e in m["query_ids"]])], zs, m["query_ids"], m["positives"], ids)
    m = json.loads(Path("data/eval_v4/structure_to_structure_scaffold_val.json").read_text())
    qids = list(m["positives"]); qi = np.array([idx[e] for e in qids]); sim = zs[qi] @ zs.T
    sim[np.arange(len(qi)), qi] = -1
    top = np.argpartition(-sim, 9, axis=1)[:, :10]
    top = np.take_along_axis(top, np.argsort(-np.take_along_axis(sim, top, 1), 1), 1)
    hit1 = np.array([ids[top[i,0]] in set(m["positives"][qids[i]]) for i in range(len(qids))], np.float32)
    hit5 = np.array([any(ids[t] in set(m["positives"][qids[i]]) for t in top[i,:5]) for i in range(len(qids))], np.float32)
    out["structure_to_structure_scaffold"] = {"hit@1": round(float(hit1.mean()), 4), "hit@5": round(float(hit5.mean()), 4)}
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--supcon-weight", type=float, default=0.0)
    ap.add_argument("--anchor-weight", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--tag", default="joint")
    ap.add_argument("--out", type=Path, default=Path("artifacts/v4_joint_multimodal"))
    args = ap.parse_args(); args.out.mkdir(parents=True, exist_ok=True); t0 = time.time()
    ents = [MoleculeEntity.from_dict(json.loads(l)) for l in Path("data/pubchem_100k/entities.jsonl").open()]
    ids = [e.entity_id for e in ents]; idx = {e: i for i, e in enumerate(ids)}
    v4 = json.loads(Path("data/pubchem_100k/splits_v4.json").read_text()); sp = v4["scaffold_split_v4"]
    tr = np.array([idx[e] for e in sp["train"]]); val = np.array([idx[e] for e in sp["val"]])
    sc = v4["scaffold_by_entity"]; code = {s: i for i, s in enumerate(sorted(set(sc.values())))}
    labels = np.array([code[sc[e]] for e in ids], dtype=np.int64)
    names = {}
    for line in Path("data/pubchem_100k/modalities.jsonl").open():
        m = json.loads(line)
        if m["modality"] == "name": names[m["entity_id"]] = m["value"]
    tf = featurize_texts([names[e] for e in ids], dim=512)
    z0 = np.load(".data_cache/v4_gine_super_seed42_emb.npy").astype(np.float32) if args.anchor_weight > 0 else None
    images = np.load(".data_cache/v4_image64_u8.npy", mmap_mode="r")
    graphs = GraphFeaturizer().featurize_entities(ents)
    ck3 = torch.load("artifacts/v4_image_alignment/finetune_seed42.pt", map_location="cpu", weights_only=False)
    ck2 = torch.load("artifacts/v4_text_alignment/name_seed42.pt", map_location="cpu", weights_only=False)
    structure = MolecularGraphEncoder(GraphEncoderConfig(**ck3["structure_config"])); structure.load_state_dict(ck3["structure_state"])
    image = StructureImageEncoder(output_dim=64, hidden_dim=96); image.load_state_dict(ck3["image_state"])
    text = TextEncoder(input_dim=512, hidden_dim=96, output_dim=64); text.load_state_dict(ck2["state_dict"])
    before = _eval_all(structure, image, text, graphs, images, tf, ents, ids, idx, val)
    print("before", before, flush=True)
    for p in list(structure.parameters()) + list(image.parameters()) + list(text.parameters()): p.requires_grad_(True)
    opt = torch.optim.AdamW(list(structure.parameters())+list(image.parameters())+list(text.parameters()), lr=1e-4, weight_decay=1e-4)
    groups = defaultdict(list)
    for i in tr: groups[int(labels[i])].append(int(i))
    groups = {k: v for k, v in groups.items() if len(v) >= 2}; gl = list(groups.values())
    rng = random.Random(args.seed + 444); hist = []
    for ep in range(args.epochs):
        structure.train(); image.train(); text.train()
        perm = torch.randperm(len(tr)).numpy(); losses = []; es = time.time()
        for st in range(0, len(perm), args.batch_size):
            bi = tr[perm[st:st+args.batch_size]]
            zs = F.normalize(structure(collate_graphs([graphs[i] for i in bi]))["mol_embedding"], dim=-1)
            zi = F.normalize(image(_imgs(np.asarray(images[bi]))), dim=-1)
            zt = F.normalize(text(tf[bi]), dim=-1)
            loss = symmetric_infonce(zs @ zi.T, temperature=.07) + symmetric_infonce(zs @ zt.T, temperature=.07)
            if args.anchor_weight > 0:
                loss = loss + args.anchor_weight * (1 - (zs * torch.from_numpy(z0[bi])).sum(1)).mean()
            if args.supcon_weight > 0:
                anchors = []; poss = []
                for _ in range(128):
                    mem = gl[rng.randrange(len(gl))]; a = rng.choice(mem); p = rng.choice(mem)
                    while p == a and len(mem) > 1: p = rng.choice(mem)
                    anchors.append(a); poss.append(p)
                sb = anchors + poss
                zsup = F.normalize(structure(collate_graphs([graphs[i] for i in sb]))["mol_embedding"], dim=-1)
                loss = loss + args.supcon_weight * supervised_contrastive_loss(zsup, torch.tensor(labels[sb]), temperature=.1)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); losses.append(float(loss))
        hist.append({"epoch": ep+1, "loss": float(np.mean(losses)), "seconds": round(time.time()-es, 1)}); print(hist[-1], flush=True)
    after = _eval_all(structure, image, text, graphs, images, tf, ents, ids, idx, val)
    print("after", after, flush=True)
    ckpt = args.out / f"{args.tag}_seed{args.seed}.pt"
    torch.save({"structure_config": structure.config.to_dict(), "structure_state": structure.state_dict(),
                "image_state": image.state_dict(), "text_state": text.state_dict()}, ckpt)
    rep = {"name": "v4-joint-multimodal-val-v1", "tag": args.tag, "epochs": args.epochs,
           "supcon_weight": args.supcon_weight, "anchor_weight": args.anchor_weight, "before": before, "after": after, "history": hist, "checkpoint": str(ckpt)}
    Path(f"reports/v4_joint_multimodal_val_{args.tag}.json").write_text(json.dumps(rep, ensure_ascii=False, indent=2) + "\n")
    print("wrote", args.tag)


if __name__ == "__main__":
    main()
