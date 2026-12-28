#!/usr/bin/env python3
"""B2: train name/description/deidentified-description text towers on V4 train."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from chemretrieval.encoders.graph import GraphEncoderConfig, GraphFeaturizer, MolecularGraphEncoder
from chemretrieval.encoders.text import TextEncoder, featurize_texts
from chemretrieval.schema import MoleculeEntity
from chemretrieval.training.losses import symmetric_infonce
from chemretrieval.training.pretrain import embed_graphs, seed_everything


def _norm(x):
    x = x.astype(np.float32)
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def _eval(q_emb, c_emb, qids, positives, ids):
    hit = {k: np.zeros(len(qids), dtype=np.float32) for k in (1, 5, 10)}
    rr = np.zeros(len(qids), dtype=np.float32)
    for st in range(0, len(qids), 128):
        q = q_emb[st:st + 128]
        sim = q @ c_emb.T
        top = np.argpartition(-sim, 9, axis=1)[:, :10]
        top = np.take_along_axis(top, np.argsort(-np.take_along_axis(sim, top, 1), 1), 1)
        for i in range(len(q)):
            pos = set(positives[qids[st + i]])
            rel = np.array([ids[t] in pos for t in top[i]])
            for k in (1, 5, 10): hit[k][st + i] = rel[:k].any()
            rr[st + i] = (1 / (np.argmax(rel) + 1)) if rel.any() else 0
    return {"hit@1": round(float(hit[1].mean()), 4), "hit@5": round(float(hit[5].mean()), 4),
            "hit@10": round(float(hit[10].mean()), 4), "mrr@10": round(float(rr.mean()), 4),
            "n_queries": len(qids)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--batch-size", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--temperature", type=float, default=.07)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", type=Path, default=Path("artifacts/v4_text_alignment"))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True); t0 = time.time()
    ents = [MoleculeEntity.from_dict(json.loads(l)) for l in Path("data/pubchem_100k/entities.jsonl").open()]
    ids = [e.entity_id for e in ents]; idx = {e: i for i, e in enumerate(ids)}
    v4 = json.loads(Path("data/pubchem_100k/splits_v4.json").read_text())
    train_ids = v4["scaffold_split_v4"]["train"]; tr = np.array([idx[e] for e in train_ids])
    names, descs = {}, {}
    for line in Path("data/pubchem_100k/modalities.jsonl").open():
        m = json.loads(line)
        if m["modality"] == "name": names[m["entity_id"]] = m["value"]
        elif m["modality"] == "description": descs[m["entity_id"]] = m["value"]
    deid = {json.loads(l)["entity_id"]: json.loads(l)["text"] for l in Path("data/pubchem_100k/descriptions_deid.jsonl").open()}
    graphs = GraphFeaturizer().featurize_entities(ents)
    ck = torch.load("artifacts/v4_gine_super/v4_scaffold_pretrained_seed42_e5.pt", map_location="cpu", weights_only=False)
    structure = MolecularGraphEncoder(GraphEncoderConfig(**ck["model_config"])); structure.load_state_dict(ck["state_dict"])
    zs = _norm(embed_graphs(structure, graphs, batch_size=512).detach().cpu().numpy())
    del graphs
    print("structure embeddings", zs.shape, round(time.time() - t0, 1), flush=True)
    variants = {"name": [names[e] for e in ids], "description": [descs[e] for e in ids],
                "description_deid": [deid[e] for e in ids]}
    report = {"name": "v4-text-alignment-val-v1", "seed": args.seed, "epochs": args.epochs,
              "structure_tower": "V4 GINE+SupCon seed42 (frozen)", "variants": {}}
    for variant, texts in variants.items():
        tf = featurize_texts(texts, dim=512)
        seed_everything(args.seed)
        text_encoder = TextEncoder(input_dim=512, hidden_dim=96, output_dim=64)
        opt = torch.optim.AdamW(text_encoder.parameters(), lr=args.lr, weight_decay=1e-4)
        hist = []
        for ep in range(args.epochs):
            perm = torch.randperm(len(tr)); tot = []; es = time.time()
            text_encoder.train()
            for st in range(0, len(perm), args.batch_size):
                bi = tr[perm[st:st + args.batch_size].numpy()]
                zt = F.normalize(text_encoder(tf[bi]), dim=-1)
                zb = torch.from_numpy(zs[bi])
                loss = symmetric_infonce(zb @ zt.T, temperature=args.temperature)
                opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); tot.append(float(loss))
            hist.append({"epoch": ep + 1, "loss": float(np.mean(tot)), "seconds": round(time.time() - es, 1)})
            print(variant, hist[-1], flush=True)
        text_encoder.eval()
        with torch.no_grad():
            zt_all = _norm(F.normalize(text_encoder(tf), dim=-1).numpy())
        vout = {"train_history": hist, "val": {}}
        for d in ("structure_to_" + variant, variant + "_to_structure"):
            mf = Path("data/eval_v4") / f"{d}_val.json"
            m = json.loads(mf.read_text())
            qids = m["query_ids"]
            if d.startswith("structure_to_"):
                q = zs[np.array([idx[e] for e in qids])]; c = zt_all[np.array([idx[e] for e in qids])] if False else zt_all
            else:
                q = zt_all[np.array([idx[e] for e in qids])]; c = zs
            vout["val"][d] = _eval(q, c, qids, m["positives"], ids)
            print(variant, d, vout["val"][d], flush=True)
        cp = args.out / f"{variant}_seed{args.seed}.pt"
        torch.save({"config": {"input_dim": 512, "hidden_dim": 96, "output_dim": 64},
                    "state_dict": text_encoder.state_dict(), "variant": variant, "seed": args.seed}, cp)
        vout["checkpoint"] = str(cp)
        report["variants"][variant] = vout
    report["notes"] = ["deid rule: replace exact leading 'name (PubChem CID n) ' with 'This compound '",
                       "name is the only non-template source text in 100k; description is a property template"]
    Path("reports/v4_text_alignment_val.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print("wrote reports/v4_text_alignment_val.json")


if __name__ == "__main__":
    main()
