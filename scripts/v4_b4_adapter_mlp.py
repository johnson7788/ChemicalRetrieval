#!/usr/bin/env python3
"""B4 nonlinear adapter: frozen GINE z0 -> B3 image space via MLP."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from chemretrieval.encoders.image import StructureImageEncoder
from chemretrieval.schema import MoleculeEntity


def _norm(a):
    a = a.astype(np.float32); return a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-12)


def main() -> None:
    ents = [MoleculeEntity.from_dict(json.loads(l)) for l in Path("data/pubchem_100k/entities.jsonl").open()]
    ids = [e.entity_id for e in ents]; idx = {e: i for i, e in enumerate(ids)}
    sp = json.loads(Path("data/pubchem_100k/splits_v4.json").read_text())["scaffold_split_v4"]
    tr = np.array([idx[e] for e in sp["train"]]); val = np.array([idx[e] for e in sp["val"]])
    z0 = torch.from_numpy(_norm(np.load(".data_cache/v4_gine_super_seed42_emb.npy")))
    target = torch.from_numpy(_norm(np.load(".data_cache/v4_b3_finetune_emb.npy")))
    seed = 42; torch.manual_seed(seed); np.random.seed(seed)
    torch.set_num_threads(8)
    mlp = nn.Sequential(nn.LayerNorm(64), nn.Linear(64, 256), nn.GELU(), nn.Dropout(0.1), nn.Linear(256, 64))
    nn.init.zeros_(mlp[-1].weight); nn.init.zeros_(mlp[-1].bias)
    opt = torch.optim.AdamW(list(mlp.parameters()), lr=1e-3, weight_decay=1e-4)
    bt = torch.from_numpy(tr); bv = torch.from_numpy(val)
    best = (-1, None)
    for ep in range(1, 101):
        mlp.train(); opt.zero_grad()
        pred = F.normalize(z0[bt] + mlp(z0[bt]), dim=-1)
        loss = (1 - (pred * target[bt]).sum(1)).mean()
        loss.backward(); opt.step()
        if ep % 10 == 0:
            mlp.eval()
            with torch.no_grad(): cv = float((F.normalize(z0[bv] + mlp(z0[bv]), dim=-1) * target[bv]).sum(1).mean())
            print(ep, round(float(loss), 4), 'valcos', round(cv, 4), flush=True)
            if cv > best[0]: best = (cv, ep)
    # use final weights; evaluate image retrieval
    mlp.eval()
    with torch.no_grad(): za = F.normalize(z0 + mlp(z0), dim=-1).numpy()
    ck3 = torch.load("artifacts/v4_image_alignment/finetune_seed42.pt", map_location="cpu", weights_only=False)
    im = StructureImageEncoder(output_dim=64, hidden_dim=96); im.load_state_dict(ck3["image_state"]); im.eval()
    u8 = np.load(".data_cache/v4_image64_u8.npy", mmap_mode="r"); zi = []
    with torch.no_grad():
        for st in range(0, len(ids), 512):
            x = torch.from_numpy((np.asarray(u8[st:st+512]).astype(np.float32)/255-.5)/.5).unsqueeze(1)
            zi.append(F.normalize(im(x), dim=-1).numpy())
    zi = _norm(np.concatenate(zi))
    import sys; sys.path.insert(0, str(Path(__file__).resolve().parent))
    from train_v4_joint_multimodal import _eval_rank
    ev = {}
    for d, q, c in (("structure_to_image", za[val], zi),
                    ("image_to_structure", zi[np.array([idx[e] for e in json.loads(Path("data/eval_v4/image_to_structure_val.json").read_text())["query_ids"]])], za)):
        m = json.loads(Path(f"data/eval_v4/{d}_val.json").read_text())
        ev[d] = _eval_rank(q, c, m["query_ids"], m["positives"], ids)
    out = {"name": "v4-b4-adapter-mlp-v1", "best_val_cos": round(best[0], 4), "best_epoch": best[1],
           "final_val_cos": round(float((F.normalize(z0[bv] + mlp(z0[bv]), dim=-1) * target[bv]).sum(1).mean()), 4),
           "same_scaffold_guard": .8777, "val": ev}
    Path("reports/v4_b4_adapter_mlp.json").write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
