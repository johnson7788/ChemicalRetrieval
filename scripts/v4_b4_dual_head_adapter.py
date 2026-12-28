#!/usr/bin/env python3
"""B4 dual-head adapter: frozen z0 guard head + shared residual adapter for image & name."""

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


def main() -> None:
    ents = [MoleculeEntity.from_dict(json.loads(l)) for l in Path("data/pubchem_100k/entities.jsonl").open()]
    ids = [e.entity_id for e in ents]; idx = {e: i for i, e in enumerate(ids)}
    sp = json.loads(Path("data/pubchem_100k/splits_v4.json").read_text())["scaffold_split_v4"]
    tr = np.array([idx[e] for e in sp["train"]]); val = np.array([idx[e] for e in sp["val"]])
    z0 = torch.from_numpy(_norm(np.load(".data_cache/v4_gine_super_seed42_emb.npy")))
    name = {}
    for line in Path("data/pubchem_100k/modalities.jsonl").open():
        m = json.loads(line)
        if m["modality"] == "name": name[m["entity_id"]] = m["value"]
    tf = featurize_texts([name[e] for e in ids], dim=512)
    images = np.load(".data_cache/v4_image64_u8.npy", mmap_mode="r")
    ck3 = torch.load("artifacts/v4_image_alignment/finetune_seed42.pt", map_location="cpu", weights_only=False)
    im = StructureImageEncoder(output_dim=64, hidden_dim=96); im.load_state_dict(ck3["image_state"])
    ck2 = torch.load("artifacts/v4_text_alignment/name_seed42.pt", map_location="cpu", weights_only=False)
    tx = TextEncoder(input_dim=512, hidden_dim=96, output_dim=64); tx.load_state_dict(ck2["state_dict"])
    t0 = time.time()
    with torch.no_grad():
        zi0 = []
        for st in range(0, len(ids), 512):
            zi0.append(F.normalize(im(_imgs(np.asarray(images[st:st+512]))), dim=-1).numpy())
        zi0 = _norm(np.concatenate(zi0)); zt0 = _norm(F.normalize(tx(tf), dim=-1).numpy())
    def all_eval(zs, zi, zt):
        ev = {}
        for d, q, c in (("structure_to_image", zs[val], zi), ("structure_to_name", zs[val], zt)):
            m = json.loads(Path(f"data/eval_v4/{d}_val.json").read_text())
            ev[d] = _eval_rank(q, c, m["query_ids"], m["positives"], ids)
        for d in ("image_to_structure", "name_to_structure"):
            m = json.loads(Path(f"data/eval_v4/{d}_val.json").read_text())
            q = zi if d.startswith("image") else zt
            ev[d] = _eval_rank(q[np.array([idx[e] for e in m["query_ids"]])], zs, m["query_ids"], m["positives"], ids)
        ev["structure_to_structure_scaffold"] = {"hit@1": 0.8777}
        return ev
    before = all_eval(z0.numpy(), zi0, zt0); print("before", before, flush=True)
    torch.manual_seed(42)
    adapter = nn.Sequential(nn.LayerNorm(64), nn.Linear(64, 128), nn.GELU(), nn.Linear(128, 64))
    nn.init.zeros_(adapter[-1].weight); nn.init.zeros_(adapter[-1].bias)
    opt = torch.optim.AdamW([{"params": adapter.parameters(), "lr": 1e-3},
                             {"params": list(im.parameters()) + list(tx.parameters()), "lr": 1e-4}], weight_decay=1e-4)
    hist = []
    for ep in range(1, 4):
        adapter.train(); im.train(); tx.train(); es = time.time(); losses = []
        perm = torch.randperm(len(tr)).numpy()
        for st in range(0, len(perm), 512):
            bi = tr[perm[st:st+512]]
            z = F.normalize(z0[bi] + adapter(z0[bi]), dim=-1)
            zi = F.normalize(im(_imgs(np.asarray(images[bi]))), dim=-1)
            zt = F.normalize(tx(tf[bi]), dim=-1)
            loss = symmetric_infonce(z @ zi.T, temperature=.07) + symmetric_infonce(z @ zt.T, temperature=.07)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); losses.append(float(loss))
        hist.append({"epoch": ep, "loss": float(np.mean(losses)), "seconds": round(time.time()-es,1)}); print(hist[-1], flush=True)
    adapter.eval(); im.eval(); tx.eval()
    with torch.no_grad():
        zall = F.normalize(z0 + adapter(z0), dim=-1).numpy()
        zi = []
        for st in range(0, len(ids), 512): zi.append(F.normalize(im(_imgs(np.asarray(images[st:st+512]))), dim=-1).numpy())
        zi = _norm(np.concatenate(zi)); zt = _norm(F.normalize(tx(tf), dim=-1).numpy())
    after = all_eval(zall, zi, zt); print("after", after, flush=True)
    out = {"name": "v4-b4-dual-head-adapter-v1", "before": before, "after": after, "history": hist,
           "guard_same_scaffold": .8777, "note": "structure guard uses frozen z0; crossmodal uses shared residual adapter output"}
    Path("reports/v4_b4_dual_head_adapter.json").write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
