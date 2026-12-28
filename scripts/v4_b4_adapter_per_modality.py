#!/usr/bin/env python3
"""B4 per-modality residual adapters on frozen z0: separate image and name heads."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from chemretrieval.encoders.image import StructureImageEncoder
from chemretrieval.encoders.text import TextEncoder, featurize_texts
from chemretrieval.schema import MoleculeEntity
from chemretrieval.training.losses import symmetric_infonce
from train_v4_joint_multimodal import _eval_rank


def _norm(a):
    a = a.astype(np.float32); return a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-12)


def _imgs(u8):
    return torch.from_numpy((u8.astype(np.float32) / 255.0 - .5) / .5).unsqueeze(1)


def _adapter():
    a = nn.Sequential(nn.LayerNorm(64), nn.Linear(64, 128), nn.GELU(), nn.Linear(128, 64))
    nn.init.zeros_(a[-1].weight); nn.init.zeros_(a[-1].bias)
    return a


def main() -> None:
    ents = [MoleculeEntity.from_dict(json.loads(l)) for l in Path("data/pubchem_100k/entities.jsonl").open()]
    ids = [e.entity_id for e in ents]; idx = {e: i for i, e in enumerate(ids)}
    sp = json.loads(Path("data/pubchem_100k/splits_v4.json").read_text())["scaffold_split_v4"]
    tr = np.array([idx[e] for e in sp["train"]]); val = np.array([idx[e] for e in sp["val"]])
    z0 = torch.from_numpy(_norm(np.load(".data_cache/v4_gine_super_seed42_emb.npy")))
    m_img = json.loads(Path("data/eval_v4/structure_to_image_val.json").read_text())
    m_rev = json.loads(Path("data/eval_v4/image_to_structure_val.json").read_text())
    images = np.load(".data_cache/v4_image64_u8.npy", mmap_mode="r")
    ck3 = torch.load("artifacts/v4_image_alignment/finetune_seed42.pt", map_location="cpu", weights_only=False)
    im = StructureImageEncoder(output_dim=64, hidden_dim=96); im.load_state_dict(ck3["image_state"])
    name = {}
    for l in Path("data/pubchem_100k/modalities.jsonl").open():
        m = json.loads(l)
        if m["modality"] == "name": name[m["entity_id"]] = m["value"]
    tf = featurize_texts([name[e] for e in ids], dim=512)
    ck2 = torch.load("artifacts/v4_text_alignment/name_seed42.pt", map_location="cpu", weights_only=False)
    tx = TextEncoder(input_dim=512, hidden_dim=96, output_dim=64); tx.load_state_dict(ck2["state_dict"])
    torch.manual_seed(42)
    out = {"name": "v4-b4-per-modality-adapter-v1", "guard_hit@1": .8777}
    # image adapter
    gi = _adapter(); opt = torch.optim.AdamW([{"params": gi.parameters(), "lr": 1e-3}, {"params": im.parameters(), "lr": 1e-4}], weight_decay=1e-4)
    for ep in range(1, 9):
        gi.train(); im.train(); perm = torch.randperm(len(tr)).numpy(); losses = []
        for st in range(0, len(perm), 512):
            bi = tr[perm[st:st+512]]
            z = F.normalize(z0[bi] + gi(z0[bi]), dim=-1)
            zi = F.normalize(im(_imgs(np.asarray(images[bi]))), dim=-1)
            loss = symmetric_infonce(z @ zi.T, temperature=.07)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); losses.append(float(loss))
        print("image", ep, round(float(np.mean(losses)), 3), flush=True)
    gi.eval(); im.eval()
    with torch.no_grad():
        zai = F.normalize(z0 + gi(z0), dim=-1).numpy(); zi = []
        for st in range(0, len(ids), 512): zi.append(F.normalize(im(_imgs(np.asarray(images[st:st+512]))), dim=-1).numpy())
        zi = _norm(np.concatenate(zi))
    out["image"] = {"structure_to_image": _eval_rank(zai[val], zi, m_img["query_ids"], m_img["positives"], ids),
                    "image_to_structure": _eval_rank(zi[np.array([idx[e] for e in m_rev["query_ids"]])], zai, m_rev["query_ids"], m_rev["positives"], ids)}
    print(out["image"], flush=True)
    # name adapter
    gt = _adapter(); opt = torch.optim.AdamW([{"params": gt.parameters(), "lr": 1e-3}, {"params": tx.parameters(), "lr": 1e-4}], weight_decay=1e-4)
    for ep in range(1, 9):
        gt.train(); tx.train(); perm = torch.randperm(len(tr)).numpy(); losses = []
        for st in range(0, len(perm), 1024):
            bi = tr[perm[st:st+1024]]
            z = F.normalize(z0[bi] + gt(z0[bi]), dim=-1)
            zt = F.normalize(tx(tf[bi]), dim=-1)
            loss = symmetric_infonce(z @ zt.T, temperature=.07)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); losses.append(float(loss))
        print("name", ep, round(float(np.mean(losses)), 3), flush=True)
    gt.eval(); tx.eval()
    with torch.no_grad(): zat = F.normalize(z0 + gt(z0), dim=-1).numpy(); zt = _norm(F.normalize(tx(tf), dim=-1).numpy())
    nt = json.loads(Path("data/eval_v4/structure_to_name_val.json").read_text()); nr = json.loads(Path("data/eval_v4/name_to_structure_val.json").read_text())
    out["name"] = {"structure_to_name": _eval_rank(zat[val], zt, nt["query_ids"], nt["positives"], ids),
                   "name_to_structure": _eval_rank(zt[np.array([idx[e] for e in nr["query_ids"]])], zat, nr["query_ids"], nr["positives"], ids)}
    print(out["name"], flush=True)
    Path("reports/v4_b4_per_modality_adapter.json").write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
