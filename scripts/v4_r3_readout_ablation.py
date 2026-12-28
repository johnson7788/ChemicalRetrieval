#!/usr/bin/env python3
"""R3 readout ablation: final mol_embedding vs mean over atom hidden states."""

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
from v4_r2_smoke import multi_positive_infonce
from v4_r2_eval import guard_hits

from chemretrieval.encoders.graph import GraphEncoderConfig, GraphFeaturizer, MolecularGraphEncoder, collate_graphs
from chemretrieval.encoders.text import TextEncoder, featurize_texts
from chemretrieval.schema import MoleculeEntity
from chemretrieval.training.losses import symmetric_infonce


def _norm(a):
    a = a.astype(np.float32); return a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-12)


def main() -> None:
    t0 = time.time()
    ents = [MoleculeEntity.from_dict(json.loads(l)) for l in Path("data/pubchem_100k/entities.jsonl").open()]
    ids = [e.entity_id for e in ents]; idx = {e: i for i, e in enumerate(ids)}
    sp = json.loads(Path("data/pubchem_100k/splits_v4.json").read_text())["scaffold_split_v4"]
    tr = np.array([idx[e] for e in sp["train"]])
    ck = torch.load("artifacts/v4_gine_super/v4_scaffold_pretrained_seed42_e5.pt", map_location="cpu", weights_only=False)
    g = MolecularGraphEncoder(GraphEncoderConfig(**ck["model_config"])); g.load_state_dict(ck["state_dict"]); g.eval()
    graphs = GraphFeaturizer().featurize_entities(ents)
    z_mol = []; z_atom = []
    with torch.no_grad():
        for st in range(0, len(ids), 512):
            b = collate_graphs([graphs[i] for i in range(st, min(st+512, len(ids)))])
            out = g(b)
            z_mol.append(out["mol_embedding"].cpu().numpy())
            h = out["atom_embeddings"]; bb = b.batch
            cnt = torch.bincount(bb, minlength=out["mol_embedding"].shape[0]).clamp_min(1).to(h.dtype).unsqueeze(1)
            mean = torch.zeros_like(out["mol_embedding"]).index_add_(0, bb, h) / cnt
            z_atom.append(F.normalize(mean, dim=-1).cpu().numpy())
    z_mol = _norm(np.concatenate(z_mol)); z_atom = _norm(np.concatenate(z_atom))
    # sanity: z_mol equals cached original GINE embedding
    cached = np.load(".data_cache/v4_gine_super_seed42_emb.npy").astype(np.float32)
    print("z_mol vs cached mean cos", float(np.mean((z_mol*cached).sum(1))), flush=True)
    names = {}; deid = {}
    for l in Path("data/pubchem_100k/modalities.jsonl").open():
        m = json.loads(l)
        if m["modality"] == "name": names[m["entity_id"]] = m["value"]
    for l in Path("data/pubchem_100k/descriptions_deid.jsonl").open():
        r = json.loads(l); deid[r["entity_id"]] = r["text"]
    tf_name = featurize_texts([names[e] for e in ids], dim=512)
    tf_deid = featurize_texts([deid[e] for e in ids], dim=512)
    gid = {}; dl = np.array([gid.setdefault(deid[e], len(gid)) for e in ids], dtype=np.int64)
    cks = {"name": torch.load("artifacts/v4_text_alignment/name_seed42.pt", map_location="cpu", weights_only=False),
           "description_deid": torch.load("artifacts/v4_text_alignment/description_deid_seed42.pt", map_location="cpu", weights_only=False)}
    zt = {}
    for k, ck2 in cks.items():
        t = TextEncoder(input_dim=512, hidden_dim=96, output_dim=64); t.load_state_dict(ck2["state_dict"]); t.eval()
        with torch.no_grad(): zt[k] = _norm(F.normalize(t(tf_name if k == "name" else tf_deid), dim=-1).numpy())
    quids = json.loads(Path("data/eval_v4/structure_to_name_val.json").read_text())["query_ids"]
    qidx = np.array([idx[e] for e in quids])

    def hit1(q, c, pos, qids):
        order = np.argsort(ids); cs = c[order]; si = np.asarray(ids)[order]
        out = np.zeros(len(qids), np.float32)
        for st in range(0, len(qids), 128):
            sim = q[st:st+128] @ cs.T
            top = sim.argmax(1)
            out[st:st+len(top)] = [si[j] in set(pos[qids[st+i]]) for i, j in enumerate(top)]
        return out

    def evaluate(tr_emb, zspace, zt_emb, mod, qid, pos):
        q = zspace[qidx]
        out = {}
        if mod == "name":
            stn = hit1(q, zt_emb, pos, qid); nts = hit1(zt_emb[qidx], zspace, pos, qid)
        else:
            stn = hit1(q, zt_emb, pos, qid); nts = hit1(zt_emb[qidx], zspace, pos, qid)
        out["structure_to_" + mod] = round(float(stn.mean()), 4)
        out[mod + "_to_structure"] = round(float(nts.mean()), 4)
        return out

    res = {}
    for rname, zr in {"mol_embedding": z_mol, "atom_mean": z_atom}.items():
        res[rname] = {}
        for mod in ("name", "description_deid"):
            target = zt[mod]; torch.manual_seed(42)
            P = nn.Linear(64, 64); nn.init.eye_(P.weight); nn.init.zeros_(P.bias)
            opt = torch.optim.AdamW(P.parameters(), lr=1e-3, weight_decay=1e-4); losses = []
            for ep in range(3):
                perm = torch.randperm(len(tr)).numpy()
                for st in range(0, len(perm), 512):
                    bi = tr[perm[st:st+512]]
                    zq = F.normalize(P(torch.from_numpy(zr[bi])), dim=-1)
                    zm = torch.from_numpy(target[bi])
                    if mod == "name": loss = symmetric_infonce(zq @ zm.T, temperature=.07)
                    else: loss = multi_positive_infonce(zq, zm, torch.from_numpy(dl[bi]), temperature=.07)
                    opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); losses.append(float(loss))
            P.eval()
            with torch.no_grad(): zz = _norm(F.normalize(P(torch.from_numpy(zr)), dim=-1).numpy())
            if mod == "name":
                m = json.loads(Path("data/eval_v4/structure_to_name_val.json").read_text())
                ev = evaluate(zr, zz, target, "name", m["query_ids"], m["positives"])
            else:
                m1 = json.loads(Path("data/eval_v4/structure_to_description_deid_val.json").read_text())
                m2 = json.loads(Path("data/eval_v4/description_deid_to_structure_val.json").read_text())
                ev = {"structure_to_description_deid": round(float(hit1(zz[qidx], target, m1["positives"], m1["query_ids"]).mean()),4),
                      "description_deid_to_structure": round(float(hit1(target[qidx], zz, m2["positives"], m2["query_ids"]).mean()),4)}
            ev["loss"] = round(float(np.mean(losses)),4); ev["params"] = sum(p.numel() for p in P.parameters())
            res[rname][mod] = ev
            print(rname, mod, ev, flush=True)
    mg = json.loads(Path("data/eval_v4/structure_to_structure_scaffold_val.json").read_text())
    guard = {"mol_embedding": round(float(guard_hits(z_mol, mg, idx).mean()),4),
             "atom_mean": round(float(guard_hits(z_atom, mg, idx).mean()),4)}
    # paired cosine between global and atom readouts
    cos_global_atom = float(np.mean((z_mol*z_atom).sum(1)))
    out = {"name": "v4-r3-readout-ablation-v1", "status": "partial: readout ablation only; image paired check pending",
           "gine": "frozen V4 GINE+SupCon seed42", "readout_dims":64,
           "train_steps":3, "train_queries":len(tr), "seed":42,
           "guard_hit1": guard, "cos_global_atom_mean":round(cos_global_atom,4),
           "results":res, "seconds":round(time.time()-t0,1),
           "note":"both readouts use same 64x64 linear projection and same InfoNCE loss; no scaffold IDs used"}
    Path("reports/v4_r3_readout_ablation.json").write_text(json.dumps(out, ensure_ascii=False, indent=2)+"\n")
    print("wrote", round(time.time()-t0,1), flush=True)


if __name__ == "__main__":
    main()
