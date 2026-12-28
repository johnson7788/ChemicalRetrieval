#!/usr/bin/env python3
"""R2 new-process evaluation from saved weights: six main directions + guard, per-query saved."""

from __future__ import annotations

import hashlib
import json
import resource
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from chemretrieval.encoders.graph import GraphEncoderConfig, GraphFeaturizer, MolecularGraphEncoder, collate_graphs
from chemretrieval.encoders.image import StructureImageEncoder
from chemretrieval.encoders.text import TextEncoder, featurize_texts
from chemretrieval.schema import MoleculeEntity

MAIN = ["structure_to_image", "image_to_structure", "structure_to_name", "name_to_structure",
        "structure_to_description_deid", "description_deid_to_structure"]


def _norm(a):
    a = a.astype(np.float32); return a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-12)


def _imgs(u8):
    return torch.from_numpy((u8.astype(np.float32) / 255.0 - .5) / .5).unsqueeze(1)


def hit1_stable(q, c, qids, posmap, ids):
    """Hit@1 with deterministic tie-break: candidate ids sorted ascending, argmax picks first."""
    ids = np.asarray(ids); order = np.argsort(ids); cs = c[order]; si = ids[order]
    out = np.zeros(len(qids), np.float32)
    for st in range(0, len(qids), 128):
        sim = q[st:st+128] @ cs.T
        top = sim.argmax(1)
        for i, j in enumerate(top):
            out[st+i] = si[j] in set(posmap[qids[st+i]])
    return out


def guard_hits(zs, mg, idx):
    qids = list(mg["positives"]); ids = list(idx); order = np.argsort(ids); zs_sorted = zs[order]; ids_sorted = np.asarray(ids)[order]
    pos_of = {e: i for i, e in enumerate(ids_sorted)}
    q = zs[np.array([idx[e] for e in qids])]
    hit = np.zeros(len(qids), np.float32)
    for st in range(0, len(qids), 128):
        sim = q[st:st+128] @ zs_sorted.T
        for k, qid in enumerate(qids[st:st+128]): sim[k, pos_of[qid]] = -1
        top = sim.argmax(1)
        for i, j in enumerate(top): hit[st+i] = ids_sorted[j] in set(mg["positives"][qids[st+i]])
    return hit


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    t0 = time.time()
    ents = [MoleculeEntity.from_dict(json.loads(l)) for l in Path("data/pubchem_100k/entities.jsonl").open()]
    ids = [e.entity_id for e in ents]; idx = {e: i for i, e in enumerate(ids)}
    valq = json.loads(Path("data/eval_v4/structure_to_image_val.json").read_text())["query_ids"]
    qidx = np.array([idx[e] for e in valq])
    graphs = GraphFeaturizer().featurize_entities(ents)
    images = np.load(".data_cache/v4_image64_u8.npy", mmap_mode="r")
    names = {}
    for l in Path("data/pubchem_100k/modalities.jsonl").open():
        m = json.loads(l)
        if m["modality"] == "name": names[m["entity_id"]] = m["value"]
    deid = {json.loads(l)["entity_id"]: json.loads(l)["text"] for l in Path("data/pubchem_100k/descriptions_deid.jsonl").open()}
    tf_name = featurize_texts([names[e] for e in ids], dim=512)
    tf_deid = featurize_texts([deid[e] for e in ids], dim=512)
    ck0 = torch.load("artifacts/v4_gine_super/v4_scaffold_pretrained_seed42_e5.pt", map_location="cpu", weights_only=False)
    def emb_struct(st):
        m = MolecularGraphEncoder(GraphEncoderConfig(**ck0["model_config"])); m.load_state_dict(st); m.eval(); out = []
        with torch.no_grad():
            for i in range(0, len(ids), 512): out.append(F.normalize(m(collate_graphs([graphs[j] for j in range(i, min(i+512, len(ids)))]))["mol_embedding"], dim=-1).numpy())
        return _norm(np.concatenate(out))
    def emb_image(st):
        m = StructureImageEncoder(output_dim=64, hidden_dim=96); m.load_state_dict(st); m.eval(); out = []
        with torch.no_grad():
            for i in range(0, len(ids), 512): out.append(F.normalize(m(_imgs(np.asarray(images[i:i+512]))), dim=-1).numpy())
        return _norm(np.concatenate(out))
    def emb_text(st, tf):
        m = TextEncoder(input_dim=512, hidden_dim=96, output_dim=64); m.load_state_dict(st); m.eval()
        with torch.no_grad(): return _norm(F.normalize(m(tf), dim=-1).numpy())

    sh = torch.load("artifacts/v4_r2/shared_full.pt", map_location="cpu", weights_only=False)
    ind = torch.load("artifacts/v4_r2/independent_full.pt", map_location="cpu", weights_only=False)
    zs = emb_struct(sh["shared_structure"]); zi = emb_image(sh["shared_image"])
    zn = emb_text(sh["shared_name"], tf_name); zd = emb_text(sh["shared_deid"], tf_deid)
    zsi = [emb_struct(st) for st in ind["ind_structure"]]
    zii = emb_image(ind["ind_image"]); zni = emb_text(ind["ind_name"], tf_name); zdi = emb_text(ind["ind_deid"], tf_deid)
    shared = {}; independent = {}; arrays = {}
    for d in MAIN:
        m = json.loads(Path(f"data/eval_v4/{d}_val.json").read_text()); qids = m["query_ids"]; pos = m["positives"]
        qsh = zs[qidx] if d.startswith("structure") else (zi if "image" in d else (zn if "name" in d else zd))[qidx]
        csh = zi if d.endswith("image") else (zn if d.endswith("name") else (zd if d.endswith("deid") else None))
        # explicit lookup instead of suffix ambiguity
        if d == "structure_to_image": qsh, csh = zs[qidx], zi
        elif d == "image_to_structure": qsh, csh = zi[qidx], zs
        elif d == "structure_to_name": qsh, csh = zs[qidx], zn
        elif d == "name_to_structure": qsh, csh = zn[qidx], zs
        elif d == "structure_to_description_deid": qsh, csh = zs[qidx], zd
        else: qsh, csh = zd[qidx], zs
        hsh = hit1_stable(qsh, csh, qids, pos, ids); shared[d] = float(hsh.mean()); arrays[f"hit1_{d}_shared"] = hsh
        k = 0 if "image" in d else (1 if "name" in d else 2)
        zz = zsi[k]; zm = zii if k == 0 else (zni if k == 1 else zdi)
        qin = zz[qidx] if d.startswith("structure") else zm[qidx]
        cin = zm if d.startswith("structure") else zz
        hin = hit1_stable(qin, cin, qids, pos, ids); independent[d] = float(hin.mean()); arrays[f"hit1_{d}_independent"] = hin
    mg = json.loads(Path("data/eval_v4/structure_to_structure_scaffold_val.json").read_text())
    gh = guard_hits(zs, mg, idx); gis = [guard_hits(z, mg, idx) for z in zsi]
    arrays["hit1_guard_shared"] = gh
    for k, g in enumerate(gis): arrays[f"hit1_guard_independent_{k}"] = g
    np.savez_compressed("artifacts/v4_r2/paired_val_per_query.npz", **arrays)
    allshared = np.mean([shared[d] for d in MAIN]); allind = np.mean([independent[d] for d in MAIN])
    out = {"name": "v4-r2-paired-val-v1", "stage": "full_v4train_seed42_unmatched_budget_exploratory",
           "seed": 42, "budget_matched": False, "shared": shared, "independent": independent,
           "shared_macro_hit1": round(float(allshared),6), "independent_macro_hit1": round(float(allind),6),
           "macro_diff_shared_minus_independent": round(float(allshared-allind),6),
           "shared_guard_hit1": round(float(gh.mean()),4),
           "independent_guard_hit1": [round(float(g.mean()),4) for g in gis],
           "independent_guard_hit1_mean": round(float(np.mean([g.mean() for g in gis])),4),
           "n_queries": len(valq), "guard_n_valid": len(gh),
           "per_query": "artifacts/v4_r2/paired_val_per_query.npz",
           "weights": {"shared":"artifacts/v4_r2/shared_full.pt", "independent":"artifacts/v4_r2/independent_full.pt",
                       "shared_sha256":sha("artifacts/v4_r2/shared_full.pt"), "independent_sha256":sha("artifacts/v4_r2/independent_full.pt")},
           "eval_seconds": round(time.time()-t0,1), "eval_peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
    Path("reports/v4_r2_paired_val.json").write_text(json.dumps(out, ensure_ascii=False, indent=2)+"\n")
    print(json.dumps(out, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
