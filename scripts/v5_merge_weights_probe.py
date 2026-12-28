#!/usr/bin/env python3
"""V5 next hypothesis: interpolate GINE+SupCon and B3 finetuned structure weights."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from v4_r2_eval import guard_hits

from chemretrieval.encoders.graph import GraphEncoderConfig, GraphFeaturizer, MolecularGraphEncoder
from chemretrieval.schema import MoleculeEntity
from chemretrieval.training.pretrain import embed_graphs


def _norm(a):
    a = a.astype(np.float32); return a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-12)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--alphas", default="0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9")
    args = ap.parse_args()
    alphas = [float(x) for x in args.alphas.split(",")]
    ents = [MoleculeEntity.from_dict(json.loads(l)) for l in Path("data/pubchem_100k/entities.jsonl").open()]
    ids = [e.entity_id for e in ents]; idx = {e: i for i, e in enumerate(ids)}
    graphs = GraphFeaturizer().featurize_entities(ents)
    ck0 = torch.load("artifacts/v4_gine_super/v4_scaffold_pretrained_seed42_e5.pt", map_location="cpu", weights_only=False)
    ck1 = torch.load("artifacts/v4_image_alignment/finetune_seed42.pt", map_location="cpu", weights_only=False)
    s0, s1 = ck0["state_dict"], ck1["structure_state"]
    assert set(s0) == set(s1)
    mg = json.loads(Path("data/eval_v4/structure_to_structure_scaffold_val.json").read_text())
    z0 = _norm(np.load(".data_cache/v4_gine_super_seed42_emb.npy").astype(np.float32))
    res = {"name": "v5-merge-weights-probe-v1", "threshold": .867679, "alphas": []}
    for a in alphas:
        t = time.time()
        st = {k: (1-a)*s0[k].float() + a*s1[k].float() for k in s0}
        m = MolecularGraphEncoder(GraphEncoderConfig(**ck0["model_config"])); m.load_state_dict(st); m.eval()
        z = _norm(embed_graphs(m, graphs, batch_size=512).detach().cpu().numpy())
        gv = float(guard_hits(z, mg, idx).mean())
        rec = {"alpha": a, "guard_hit1": round(gv,4), "guard_pass": gv >= .867679,
               "seconds": round(time.time()-t,1)}
        res["alphas"].append(rec); print(rec, flush=True)
    res["any_guard_pass"] = any(x["guard_pass"] for x in res["alphas"])
    Path("reports/v5_merge_weights_probe.json").write_text(json.dumps(res, ensure_ascii=False, indent=2)+"\n")
    print("any", res["any_guard_pass"], flush=True)


if __name__ == "__main__":
    main()
