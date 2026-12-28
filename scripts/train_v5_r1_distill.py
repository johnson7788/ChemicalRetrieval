#!/usr/bin/env python3
"""V5-1: relation distillation from frozen z0 top-k cosine distribution."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from v4_r2_eval import guard_hits, hit1_stable
from v4_r2_smoke import multi_positive_infonce

from chemretrieval.encoders.graph import GraphEncoderConfig, GraphFeaturizer, MolecularGraphEncoder, collate_graphs
from chemretrieval.encoders.image import StructureImageEncoder
from chemretrieval.encoders.text import TextEncoder, featurize_texts
from chemretrieval.schema import MoleculeEntity
from chemretrieval.training.losses import symmetric_infonce
from chemretrieval.training.pretrain import embed_graphs

MAIN = ["structure_to_image", "image_to_structure", "structure_to_name", "name_to_structure",
        "structure_to_description_deid", "description_deid_to_structure"]


def _norm(a):
    a = a.astype(np.float32); return a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-12)


def _imgs(u8):
    return torch.from_numpy((u8.astype(np.float32) / 255.0 - .5) / .5).unsqueeze(1)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--distill-weight", type=float, default=0.0)
    ap.add_argument("--distill-k", type=int, default=20)
    ap.add_argument("--distill-temp", type=float, default=.05)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--tag", default="w0")
    ap.add_argument("--structure-ckpt", default="")
    args = ap.parse_args()
    t0 = time.time(); outdir = Path("artifacts/v5_r1"); outdir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    ents = [MoleculeEntity.from_dict(json.loads(l)) for l in Path("data/pubchem_100k/entities.jsonl").open()]
    ids = [e.entity_id for e in ents]; idx = {e: i for i, e in enumerate(ids)}
    sp = json.loads(Path("data/pubchem_100k/splits_v4.json").read_text())["scaffold_split_v4"]
    tr = np.array([idx[e] for e in sp["train"]]); val = np.array([idx[e] for e in sp["val"]])
    names = {}
    for l in Path("data/pubchem_100k/modalities.jsonl").open():
        m = json.loads(l)
        if m["modality"] == "name": names[m["entity_id"]] = m["value"]
    deid = {json.loads(l)["entity_id"]: json.loads(l)["text"] for l in Path("data/pubchem_100k/descriptions_deid.jsonl").open()}
    gid = {}; dl = np.array([gid.setdefault(deid[e], len(gid)) for e in ids], dtype=np.int64)
    tf_name = featurize_texts([names[e] for e in ids], dim=512)
    tf_deid = featurize_texts([deid[e] for e in ids], dim=512)
    images = np.load(".data_cache/v4_image64_u8.npy", mmap_mode="r")
    graphs = GraphFeaturizer().featurize_entities(ents)
    z0 = _norm(np.load(".data_cache/v4_gine_super_seed42_emb.npy").astype(np.float32))
    ck3 = torch.load("artifacts/v4_image_alignment/finetune_seed42.pt", map_location="cpu", weights_only=False)
    ck_n = torch.load("artifacts/v4_text_alignment/name_seed42.pt", map_location="cpu", weights_only=False)
    ck_d = torch.load("artifacts/v4_text_alignment/description_deid_seed42.pt", map_location="cpu", weights_only=False)
    structure = MolecularGraphEncoder(GraphEncoderConfig(**ck3["structure_config"])); structure.load_state_dict(ck3["structure_state"])
    if args.structure_ckpt:
        sc = torch.load(args.structure_ckpt, map_location="cpu", weights_only=False)
        structure.load_state_dict(sc.get("structure_state", sc))
    image = StructureImageEncoder(output_dim=64, hidden_dim=96); image.load_state_dict(ck3["image_state"])
    text = TextEncoder(input_dim=512, hidden_dim=96, output_dim=64); text.load_state_dict(ck_n["state_dict"])
    dtext = TextEncoder(input_dim=512, hidden_dim=96, output_dim=64); dtext.load_state_dict(ck_d["state_dict"])
    params = list(structure.parameters()) + list(image.parameters()) + list(text.parameters()) + list(dtext.parameters())
    opt = torch.optim.AdamW(params, lr=1e-4, weight_decay=1e-4)
    hist = []
    for ep in range(args.epochs):
        structure.train(); image.train(); text.train(); dtext.train(); es = time.time()
        perm = torch.randperm(len(tr), generator=torch.Generator().manual_seed(args.seed + ep)).numpy()
        acc = {k: [] for k in ["img", "name", "deid", "kd", "total"]}
        for st in range(0, len(perm), args.batch_size):
            bi = tr[perm[st:st+args.batch_size]]
            zs = F.normalize(structure(collate_graphs([graphs[i] for i in bi]))["mol_embedding"], dim=-1)
            zi = F.normalize(image(_imgs(np.asarray(images[bi]))), dim=-1)
            zn = F.normalize(text(tf_name[bi]), dim=-1)
            zd = F.normalize(dtext(tf_deid[bi]), dim=-1)
            l_img = symmetric_infonce(zs @ zi.T, temperature=.07)
            l_name = symmetric_infonce(zs @ zn.T, temperature=.07)
            l_deid = multi_positive_infonce(zs, zd, torch.from_numpy(dl[bi]), temperature=.07)
            total = l_img + l_name + l_deid
            if args.distill_weight > 0:
                zb = torch.from_numpy(z0[bi])
                s0 = zb @ zb.T; s0.fill_diagonal_(float("-inf"))
                _, idxk = s0.topk(args.distill_k, dim=1)
                p = torch.softmax(s0.gather(1, idxk) / args.distill_temp, dim=1)
                q = torch.softmax((zs @ zs.T).gather(1, idxk) / args.distill_temp, dim=1)
                kd = (p * (p.clamp_min(1e-12).log() - q.clamp_min(1e-12).log())).sum(dim=1).mean()
                total = total + args.distill_weight * kd
                acc["kd"].append(float(kd))
            opt.zero_grad(set_to_none=True); total.backward(); opt.step()
            for k, v in zip(("img", "name", "deid", "total"), (l_img, l_name, l_deid, total)):
                acc[k].append(float(v))
        hist.append({"epoch": ep+1, **{k: round(float(np.mean(v)),4) for k,v in acc.items() if v}, "seconds": round(time.time()-es,1)})
        print(hist[-1], flush=True)

    # full validation, six directions with stable tie ordering
    structure.eval(); image.eval(); text.eval(); dtext.eval()
    with torch.no_grad():
        zs = _norm(embed_graphs(structure, graphs, batch_size=512).detach().cpu().numpy())
        zi = _norm(np.concatenate([F.normalize(image(_imgs(np.asarray(images[i:i+512]))), dim=-1).numpy() for i in range(0, len(ids), 512)]))
        zn = _norm(F.normalize(text(tf_name), dim=-1).numpy())
        zd = _norm(F.normalize(dtext(tf_deid), dim=-1).numpy())
    qidx = np.array([idx[e] for e in json.loads(Path("data/eval_v4/structure_to_image_val.json").read_text())["query_ids"]])
    ev = {}; per = {}
    for d in MAIN:
        m = json.loads(Path(f"data/eval_v4/{d}_val.json").read_text())
        if d == "structure_to_image": q, c = zs[qidx], zi
        elif d == "image_to_structure": q, c = zi[qidx], zs
        elif d == "structure_to_name": q, c = zs[qidx], zn
        elif d == "name_to_structure": q, c = zn[qidx], zs
        elif d == "structure_to_description_deid": q, c = zs[qidx], zd
        else: q, c = zd[qidx], zs
        hit = hit1_stable(q, c, m["query_ids"], m["positives"], ids)
        ev[d] = round(float(hit.mean()), 4); per["hit1_" + d] = hit
    mg = json.loads(Path("data/eval_v4/structure_to_structure_scaffold_val.json").read_text())
    gh = guard_hits(zs, mg, idx); ev["structure_to_structure_scaffold"] = round(float(gh.mean()), 4); per["hit1_guard"] = gh
    macro = float(np.mean([ev[d] for d in MAIN]))
    out = {"name": "v5-r1-distill-seed42", "tag": args.tag, "seed": args.seed, "epochs": args.epochs,
           "distill_weight": args.distill_weight, "distill_k": args.distill_k, "distill_temp": args.distill_temp,
           "history": hist, "metrics": ev, "macro_hit1": round(macro, 4),
           "guard_threshold": .867679, "seconds": round(time.time()-t0,1)}
    (outdir / f"per_query_{args.tag}.npz").write_bytes(b"")  # placeholder overwritten below
    np.savez_compressed(outdir / f"per_query_{args.tag}.npz", **per)
    torch.save({"structure_state": structure.state_dict(), "image_state": image.state_dict(),
                "text_state": text.state_dict(), "deid_state": dtext.state_dict()}, outdir / f"{args.tag}.pt")
    Path(f"reports/v5_r1_distill_{args.tag}_seed42.json").write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n")
    print("WROTE", args.tag, json.dumps(ev), round(macro,4), flush=True)


if __name__ == "__main__":
    main()
