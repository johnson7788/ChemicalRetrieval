#!/usr/bin/env python3
"""R2 full V4-train exploratory run (budget still unmatched)."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from v4_r2_smoke import multi_positive_infonce, _imgs
from chemretrieval.encoders.graph import GraphEncoderConfig, GraphFeaturizer, MolecularGraphEncoder, collate_graphs
from chemretrieval.encoders.image import StructureImageEncoder
from chemretrieval.encoders.text import TextEncoder, featurize_texts
from chemretrieval.schema import MoleculeEntity
from chemretrieval.training.losses import symmetric_infonce


def main() -> None:
    t0 = time.time(); outdir = Path("artifacts/v4_r2"); outdir.mkdir(parents=True, exist_ok=True)
    ents = [MoleculeEntity.from_dict(json.loads(l)) for l in Path("data/pubchem_100k/entities.jsonl").open()]
    ids = [e.entity_id for e in ents]; idx = {e: i for i, e in enumerate(ids)}
    splits = json.loads(Path("data/pubchem_100k/splits_v4.json").read_text())["scaffold_split_v4"]
    tr = np.array([idx[e] for e in splits["train"]])
    names = {}; deid = {}
    for l in Path("data/pubchem_100k/modalities.jsonl").open():
        m = json.loads(l)
        if m["modality"] == "name": names[m["entity_id"]] = m["value"]
    for l in Path("data/pubchem_100k/descriptions_deid.jsonl").open():
        r = json.loads(l); deid[r["entity_id"]] = r["text"]
    gid = {}; dl = np.array([gid.setdefault(deid[e], len(gid)) for e in ids], dtype=np.int64)
    tf_name = featurize_texts([names[e] for e in ids], dim=512)
    tf_deid = featurize_texts([deid[e] for e in ids], dim=512)
    graphs = GraphFeaturizer().featurize_entities(ents)
    images = np.load(".data_cache/v4_image64_u8.npy", mmap_mode="r")
    ck0 = torch.load("artifacts/v4_gine_super/v4_scaffold_pretrained_seed42_e5.pt", map_location="cpu", weights_only=False)
    ckimg = torch.load("artifacts/v4_image_alignment/frozen_seed42.pt", map_location="cpu", weights_only=False)
    ckname = torch.load("artifacts/v4_text_alignment/name_seed42.pt", map_location="cpu", weights_only=False)
    ckdeid = torch.load("artifacts/v4_text_alignment/description_deid_seed42.pt", map_location="cpu", weights_only=False)
    def make_struct():
        m = MolecularGraphEncoder(GraphEncoderConfig(**ck0["model_config"])); m.load_state_dict(ck0["state_dict"]); return m
    def make_image():
        m = StructureImageEncoder(output_dim=64, hidden_dim=96); m.load_state_dict(ckimg["image_state"]); return m
    def make_text(ck):
        m = TextEncoder(input_dim=512, hidden_dim=96, output_dim=64); m.load_state_dict(ck["state_dict"]); return m

    shared_s = make_struct(); shared_i = make_image(); shared_n = make_text(ckname); shared_d = make_text(ckdeid)
    ind_s = [make_struct() for _ in range(3)]
    ind_i = make_image(); ind_n = make_text(ckname); ind_d = make_text(ckdeid)
    perm = torch.randperm(len(tr), generator=torch.Generator().manual_seed(42)).numpy()
    batches = [tr[perm[st:st+512]] for st in range(0, len(tr), 512)]

    sp = list(shared_s.parameters()) + list(shared_i.parameters()) + list(shared_n.parameters()) + list(shared_d.parameters())
    opt = torch.optim.AdamW(sp, lr=1e-4, weight_decay=1e-4); losses = []
    for bi in batches:
        zs = F.normalize(shared_s(collate_graphs([graphs[i] for i in bi]))["mol_embedding"], dim=-1)
        zi = F.normalize(shared_i(_imgs(np.asarray(images[bi]))), dim=-1)
        zn = F.normalize(shared_n(tf_name[bi]), dim=-1); zd = F.normalize(shared_d(tf_deid[bi]), dim=-1)
        loss = symmetric_infonce(zs @ zi.T, temperature=.07) + symmetric_infonce(zs @ zn.T, temperature=.07) + multi_positive_infonce(zs, zd, torch.from_numpy(dl[bi]), temperature=.07)
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); losses.append(float(loss))
    print("shared done", round(float(np.mean(losses)),4), round(time.time()-t0,1), flush=True)

    def train_ind(st, mod, kind):
        opt = torch.optim.AdamW(list(st.parameters()) + list(mod.parameters()), lr=1e-4, weight_decay=1e-4); losses = []
        for bi in batches:
            zs = F.normalize(st(collate_graphs([graphs[i] for i in bi]))["mol_embedding"], dim=-1)
            if kind == "image": zm = F.normalize(mod(_imgs(np.asarray(images[bi]))), dim=-1); loss = symmetric_infonce(zs @ zm.T, temperature=.07)
            elif kind == "name": zm = F.normalize(mod(tf_name[bi]), dim=-1); loss = symmetric_infonce(zs @ zm.T, temperature=.07)
            else: zm = F.normalize(mod(tf_deid[bi]), dim=-1); loss = multi_positive_infonce(zs, zm, torch.from_numpy(dl[bi]), temperature=.07)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); losses.append(float(loss))
        return round(float(np.mean(losses)),4)
    il = {"image": train_ind(ind_s[0], ind_i, "image"), "name": train_ind(ind_s[1], ind_n, "name"), "deid": train_ind(ind_s[2], ind_d, "deid")}
    print("independent done", il, round(time.time()-t0,1), flush=True)
    torch.save({"shared_structure": shared_s.state_dict(), "shared_image": shared_i.state_dict(), "shared_name": shared_n.state_dict(), "shared_deid": shared_d.state_dict()}, outdir/"shared_full.pt")
    torch.save({"ind_structure": [s.state_dict() for s in ind_s], "ind_image": ind_i.state_dict(), "ind_name": ind_n.state_dict(), "ind_deid": ind_d.state_dict()}, outdir/"independent_full.pt")
    meta = {"n_train": len(tr), "steps": len(batches), "epochs": 1, "batch_size": 512,
            "shared_loss": round(float(np.mean(losses)),4), "independent_losses": il,
            "seconds": round(time.time()-t0,1), "budget_matched": False, "stage": "full_v4train_unmatched_exploratory"}
    Path("reports/v4_r2_train_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2)+"\n")
    print("wrote checkpoints", meta, flush=True)


if __name__ == "__main__":
    main()
