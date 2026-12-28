#!/usr/bin/env python3
"""Evaluate six main directions for weight-interpolated structure (alpha 0.1 vs 0)."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from v4_r2_eval import guard_hits, hit1_stable
from chemretrieval.encoders.graph import GraphEncoderConfig, GraphFeaturizer, MolecularGraphEncoder
from chemretrieval.encoders.image import StructureImageEncoder
from chemretrieval.encoders.text import TextEncoder, featurize_texts
from chemretrieval.schema import MoleculeEntity
from chemretrieval.training.pretrain import embed_graphs

MAIN = ["structure_to_image", "image_to_structure", "structure_to_name", "name_to_structure",
        "structure_to_description_deid", "description_deid_to_structure"]


def _norm(a):
    a = a.astype(np.float32); return a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-12)


def _imgs(u8):
    return torch.from_numpy((u8.astype(np.float32) / 255.0 - .5) / .5).unsqueeze(1)


def main():
    t0 = time.time()
    ents = [MoleculeEntity.from_dict(json.loads(l)) for l in Path("data/pubchem_100k/entities.jsonl").open()]
    ids = [e.entity_id for e in ents]; idx = {e: i for i, e in enumerate(ids)}
    graphs = GraphFeaturizer().featurize_entities(ents)
    images = np.load(".data_cache/v4_image64_u8.npy", mmap_mode="r")
    names = {}; deid = {}
    for l in Path("data/pubchem_100k/modalities.jsonl").open():
        m = json.loads(l)
        if m["modality"] == "name": names[m["entity_id"]] = m["value"]
    deid = {json.loads(l)["entity_id"]: json.loads(l)["text"] for l in Path("data/pubchem_100k/descriptions_deid.jsonl").open()}
    tf_name = featurize_texts([names[e] for e in ids], dim=512)
    tf_deid = featurize_texts([deid[e] for e in ids], dim=512)
    qids = json.loads(Path("data/eval_v4/structure_to_image_val.json").read_text())["query_ids"]
    qidx = np.array([idx[e] for e in qids])
    ck0 = torch.load("artifacts/v4_gine_super/v4_scaffold_pretrained_seed42_e5.pt", map_location="cpu", weights_only=False)
    ck1 = torch.load("artifacts/v4_image_alignment/finetune_seed42.pt", map_location="cpu", weights_only=False)
    s0, s1 = ck0["state_dict"], ck1["structure_state"]
    img = StructureImageEncoder(output_dim=64, hidden_dim=96); img.load_state_dict(ck1["image_state"]); img.eval()
    ckn = torch.load("artifacts/v4_text_alignment/name_seed42.pt", map_location="cpu", weights_only=False)
    ckd = torch.load("artifacts/v4_text_alignment/description_deid_seed42.pt", map_location="cpu", weights_only=False)
    tn = TextEncoder(input_dim=512, hidden_dim=96, output_dim=64); tn.load_state_dict(ckn["state_dict"]); tn.eval()
    td = TextEncoder(input_dim=512, hidden_dim=96, output_dim=64); td.load_state_dict(ckd["state_dict"]); td.eval()
    with torch.no_grad():
        zi = _norm(np.concatenate([F.normalize(img(_imgs(np.asarray(images[i:i+512]))), dim=-1).numpy() for i in range(0, len(ids), 512)]))
        zn = _norm(F.normalize(tn(tf_name), dim=-1).numpy()); zd = _norm(F.normalize(td(tf_deid), dim=-1).numpy())
    mg = json.loads(Path("data/eval_v4/structure_to_structure_scaffold_val.json").read_text())
    results = {}
    for a in (0.0, 0.1):
        st = {k: (1-a)*s0[k].float() + a*s1[k].float() for k in s0}
        m = MolecularGraphEncoder(GraphEncoderConfig(**ck0["model_config"])); m.load_state_dict(st); m.eval()
        with torch.no_grad(): zs = _norm(embed_graphs(m, graphs, batch_size=512).detach().cpu().numpy())
        ev = {}; per = {}
        for d in MAIN:
            mm = json.loads(Path(f"data/eval_v4/{d}_val.json").read_text())
            if d == "structure_to_image": q, c = zs[qidx], zi
            elif d == "image_to_structure": q, c = zi[qidx], zs
            elif d == "structure_to_name": q, c = zs[qidx], zn
            elif d == "name_to_structure": q, c = zn[qidx], zs
            elif d == "structure_to_description_deid": q, c = zs[qidx], zd
            else: q, c = zd[qidx], zs
            hit = hit1_stable(q, c, mm["query_ids"], mm["positives"], ids); ev[d] = round(float(hit.mean()),4); per["hit1_"+d] = hit
        gh = guard_hits(zs, mg, idx); ev["structure_to_structure_scaffold"] = round(float(gh.mean()),4); per["hit1_guard"] = gh
        results[str(a)] = {"metrics": ev, "macro_hit1": round(float(np.mean([ev[d] for d in MAIN])),4)}
        np.savez_compressed(f"artifacts/v5_merge_alpha{str(a).replace('.','')}_per_query.npz", **per)
        print(a, results[str(a)], flush=True)
    out = {"name": "v5-merge-alpha-eval-v1", "alphas": [0.0,0.1], "results": results,
           "threshold_guard": .867679,
           "alpha01_guard_pass": results["0.1"]["metrics"]["structure_to_structure_scaffold"] >= .867679,
           "seconds": round(time.time()-t0,1)}
    Path("reports/v5_merge_alpha_eval.json").write_text(json.dumps(out, ensure_ascii=False, indent=2)+"\n")


if __name__ == "__main__":
    main()
