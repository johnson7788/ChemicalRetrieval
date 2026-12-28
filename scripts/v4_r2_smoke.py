#!/usr/bin/env python3
"""R2 seed42 smoke: shared GINE vs three independent structure towers (unmatched budget; exploratory)."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_v4_joint_multimodal import _eval_rank

from chemretrieval.encoders.graph import GraphEncoderConfig, GraphFeaturizer, MolecularGraphEncoder, collate_graphs
from chemretrieval.encoders.image import StructureImageEncoder
from chemretrieval.encoders.text import TextEncoder, featurize_texts
from chemretrieval.schema import MoleculeEntity
from chemretrieval.training.losses import symmetric_infonce

MAIN = ["structure_to_image", "image_to_structure", "structure_to_name", "name_to_structure",
        "structure_to_description_deid", "description_deid_to_structure"]


def _norm(a):
    a = a.astype(np.float32); return a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-12)


def _imgs(u8):
    return torch.from_numpy((u8.astype(np.float32) / 255.0 - .5) / .5).unsqueeze(1)


def multi_positive_infonce(zs, zt, labels, temperature=.07):
    sim = zs @ zt.T / temperature
    log_prob = sim.log_softmax(dim=-1)
    pos = labels[:, None] == labels[None, :]
    return -log_prob.masked_fill(~pos, float("-inf")).logsumexp(dim=-1).mean()


def main() -> None:
    t0 = time.time(); outdir = Path("artifacts/v4_r2_smoke"); outdir.mkdir(parents=True, exist_ok=True)
    ents = [MoleculeEntity.from_dict(json.loads(l)) for l in Path("data/pubchem_100k/entities.jsonl").open()]
    ids = [e.entity_id for e in ents]; idx = {e: i for i, e in enumerate(ids)}
    splits = json.loads(Path("data/pubchem_100k/splits_v4.json").read_text())["scaffold_split_v4"]
    rng = np.random.default_rng(42); tr = rng.choice(np.array([idx[e] for e in splits["train"]]), 2048, replace=False)
    val = np.array([idx[e] for e in splits["val"]])
    names = {}; deid = {}
    for l in Path("data/pubchem_100k/modalities.jsonl").open():
        m = json.loads(l)
        if m["modality"] == "name": names[m["entity_id"]] = m["value"]
    for l in Path("data/pubchem_100k/descriptions_deid.jsonl").open():
        r = json.loads(l); deid[r["entity_id"]] = r["text"]
    gid = {}; dl = []
    for e in ids: dl.append(gid.setdefault(deid[e], len(gid)))
    dl = np.array(dl, dtype=np.int64)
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
    # same data order for every group/task: one fixed permutation, 4 batches of 512 (one pass over 2048)
    perm = torch.randperm(2048, generator=torch.Generator().manual_seed(42)).numpy()
    batches = [tr[perm[st:st+512]] for st in range(0, 2048, 512)]

    def train_shared():
        params = list(shared_s.parameters()) + list(shared_i.parameters()) + list(shared_n.parameters()) + list(shared_d.parameters())
        opt = torch.optim.AdamW(params, lr=1e-4, weight_decay=1e-4); losses = []
        for bi in batches:
            zs = F.normalize(shared_s(collate_graphs([graphs[i] for i in bi]))["mol_embedding"], dim=-1)
            zi = F.normalize(shared_i(_imgs(np.asarray(images[bi]))), dim=-1)
            zn = F.normalize(shared_n(tf_name[bi]), dim=-1); zd = F.normalize(shared_d(tf_deid[bi]), dim=-1)
            loss = (symmetric_infonce(zs @ zi.T, temperature=.07) + symmetric_infonce(zs @ zn.T, temperature=.07)
                    + multi_positive_infonce(zs, zd, torch.from_numpy(dl[bi]), temperature=.07))
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); losses.append(float(loss))
        return {"loss": round(float(np.mean(losses)),4), "steps": len(losses)}

    def train_independent(st, mod, kind):
        opt = torch.optim.AdamW(list(st.parameters()) + list(mod.parameters()), lr=1e-4, weight_decay=1e-4); losses=[]
        for bi in batches:
            zs = F.normalize(st(collate_graphs([graphs[i] for i in bi]))["mol_embedding"], dim=-1)
            if kind == "image":
                zm = F.normalize(mod(_imgs(np.asarray(images[bi]))), dim=-1)
                loss = symmetric_infonce(zs @ zm.T, temperature=.07)
            elif kind == "name":
                zm = F.normalize(mod(tf_name[bi]), dim=-1); loss = symmetric_infonce(zs @ zm.T, temperature=.07)
            else:
                zm = F.normalize(mod(tf_deid[bi]), dim=-1)
                loss = multi_positive_infonce(zs, zm, torch.from_numpy(dl[bi]), temperature=.07)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); losses.append(float(loss))
        return {"loss": round(float(np.mean(losses)),4), "steps": len(losses)}

    hist = {"shared": train_shared()}
    hist["ind_image"] = train_independent(ind_s[0], ind_i, "image")
    hist["ind_name"] = train_independent(ind_s[1], ind_n, "name")
    hist["ind_deid"] = train_independent(ind_s[2], ind_d, "deid")
    print("trained", hist, round(time.time()-t0,1), flush=True)

    def embed_struct(model):
        model.eval(); out=[]
        with torch.no_grad():
            for st in range(0, len(ids), 512):
                out.append(F.normalize(model(collate_graphs([graphs[i] for i in range(st, min(st+512, len(ids)))]))["mol_embedding"], dim=-1).numpy())
        return _norm(np.concatenate(out))
    def embed_image(model):
        model.eval(); out=[]
        with torch.no_grad():
            for st in range(0, len(ids), 512): out.append(F.normalize(model(_imgs(np.asarray(images[st:st+512]))), dim=-1).numpy())
        return _norm(np.concatenate(out))
    def embed_text(model, tf):
        model.eval()
        with torch.no_grad(): return _norm(F.normalize(model(tf), dim=-1).numpy())

    z_shared = embed_struct(shared_s); zi = embed_image(shared_i); zn = embed_text(shared_n, tf_name); zd = embed_text(shared_d, tf_deid)
    z_ind = [embed_struct(s) for s in ind_s]
    # for independent directions each model is one pair; all modality encoders are ind_i/ind_n/ind_d for paired arms
    zi_ind = embed_image(ind_i); zn_ind = embed_text(ind_n, tf_name); zd_ind = embed_text(ind_d, tf_deid)
    def six_metrics(zs, zi_, zn_, zd_):
        ev = {}
        for d in MAIN:
            m = json.loads(Path(f"data/eval_v4/{d}_val.json").read_text())
            if d == "structure_to_image": q, c = zs[val], zi_
            elif d == "image_to_structure": q, c = zi_[np.array([idx[e] for e in m["query_ids"]])], zs
            elif d == "structure_to_name": q, c = zs[val], zn_
            elif d == "name_to_structure": q, c = zn_[np.array([idx[e] for e in m["query_ids"]])], zs
            elif d == "structure_to_description_deid": q, c = zs[val], zd_
            else: q, c = zd_[np.array([idx[e] for e in m["query_ids"]])], zs
            ev[d] = _eval_rank(q, c, m["query_ids"], m["positives"], ids)["hit@1"]
        return ev
    shared_ev = six_metrics(z_shared, zi, zn, zd)
    # independent: pair-specific structure embedding; normal structure arms
    ind_ev = {
      "structure_to_image": _eval_rank(z_ind[0][val], zi_ind, json.loads(Path("data/eval_v4/structure_to_image_val.json").read_text())["query_ids"], json.loads(Path("data/eval_v4/structure_to_image_val.json").read_text())["positives"], ids)["hit@1"],
      "image_to_structure": _eval_rank(zi_ind[np.array([idx[e] for e in json.loads(Path("data/eval_v4/image_to_structure_val.json").read_text())["query_ids"]])], z_ind[0], json.loads(Path("data/eval_v4/image_to_structure_val.json").read_text())["query_ids"], json.loads(Path("data/eval_v4/image_to_structure_val.json").read_text())["positives"], ids)["hit@1"],
    }
    # simpler remaining independent dirs via helper building per-direction
    m_nt = json.loads(Path("data/eval_v4/structure_to_name_val.json").read_text()); m_ns = json.loads(Path("data/eval_v4/name_to_structure_val.json").read_text())
    m_dt = json.loads(Path("data/eval_v4/structure_to_description_deid_val.json").read_text()); m_ds = json.loads(Path("data/eval_v4/description_deid_to_structure_val.json").read_text())
    ind_ev["structure_to_name"] = _eval_rank(z_ind[1][val], zn_ind, m_nt["query_ids"], m_nt["positives"], ids)["hit@1"]
    ind_ev["name_to_structure"] = _eval_rank(zn_ind[np.array([idx[e] for e in m_ns["query_ids"]])], z_ind[1], m_ns["query_ids"], m_ns["positives"], ids)["hit@1"]
    ind_ev["structure_to_description_deid"] = _eval_rank(z_ind[2][val], zd_ind, m_dt["query_ids"], m_dt["positives"], ids)["hit@1"]
    ind_ev["description_deid_to_structure"] = _eval_rank(zd_ind[np.array([idx[e] for e in m_ds["query_ids"]])], z_ind[2], m_ds["query_ids"], m_ds["positives"], ids)["hit@1"]
    mg = json.loads(Path("data/eval_v4/structure_to_structure_scaffold_val.json").read_text())
    gq = list(mg["positives"]); gidx = np.array([idx[e] for e in gq])
    def guard(zs):
        sim = zs[gidx] @ zs.T; sim[np.arange(len(gidx)), gidx] = -1
        top = np.argpartition(-sim, 9, axis=1)[:, :10]
        top = np.take_along_axis(top, np.argsort(-np.take_along_axis(sim, top, 1), 1), 1)
        return round(float(np.mean([ids[top[i,0]] in set(mg["positives"][gq[i]]) for i in range(len(gq))])), 4)
    shared_guard = guard(z_shared)
    ind_guards = [guard(z_ind[k]) for k in range(3)]
    out = {"name": "v4-r2-smoke-seed42", "stage": "smoke_only_unmatched_budget_exploratory",
           "n_train": 2048, "steps": 4, "history": hist, "shared": shared_ev, "independent": ind_ev,
           "shared_guard_hit1": shared_guard, "independent_guard_hit1": ind_guards,
           "independent_guard_hit1_mean": round(float(np.mean(ind_guards)), 4),
           "shared_macro": round(float(np.mean(list(shared_ev.values()))),4),
           "independent_macro": round(float(np.mean(list(ind_ev.values()))),4)}
    Path("reports/v4_r2_smoke_seed42.json").write_text(json.dumps(out, ensure_ascii=False, indent=2)+"\n")
    print(json.dumps(out, ensure_ascii=False, indent=2), flush=True)
    torch.save({"shared_structure": shared_s.state_dict(), "shared_image": shared_i.state_dict(), "shared_name": shared_n.state_dict(), "shared_deid": shared_d.state_dict()}, outdir/"shared_smoke.pt")
    torch.save({"ind_structure": [s.state_dict() for s in ind_s], "ind_image": ind_i.state_dict(), "ind_name": ind_n.state_dict(), "ind_deid": ind_d.state_dict()}, outdir/"independent_smoke.pt")


if __name__ == "__main__":
    main()
