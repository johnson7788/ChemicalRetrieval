#!/usr/bin/env python3
"""Recompute the R2 smoke guard with self-exclusion from saved smoke weights."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from chemretrieval.encoders.graph import GraphEncoderConfig, GraphFeaturizer, MolecularGraphEncoder, collate_graphs
from chemretrieval.schema import MoleculeEntity


def _norm(a):
    a = a.astype(np.float32); return a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-12)


def main() -> None:
    ents = [MoleculeEntity.from_dict(json.loads(l)) for l in Path("data/pubchem_100k/entities.jsonl").open()]
    ids = [e.entity_id for e in ents]; idx = {e: i for i, e in enumerate(ids)}
    graphs = GraphFeaturizer().featurize_entities(ents)
    ck0 = torch.load("artifacts/v4_gine_super/v4_scaffold_pretrained_seed42_e5.pt", map_location="cpu", weights_only=False)
    def emb(st):
        m = MolecularGraphEncoder(GraphEncoderConfig(**ck0["model_config"])); m.load_state_dict(st); m.eval(); out = []
        with torch.no_grad():
            for i in range(0, len(ids), 512):
                out.append(F.normalize(m(collate_graphs([graphs[j] for j in range(i, min(i+512, len(ids)))]))["mol_embedding"], dim=-1).numpy())
        return _norm(np.concatenate(out))
    mg = json.loads(Path("data/eval_v4/structure_to_structure_scaffold_val.json").read_text())
    gq = list(mg["positives"]); gidx = np.array([idx[e] for e in gq])
    def guard(zs):
        sim = zs[gidx] @ zs.T; sim[np.arange(len(gidx)), gidx] = -1
        top = np.argpartition(-sim, 9, axis=1)[:, :10]
        top = np.take_along_axis(top, np.argsort(-np.take_along_axis(sim, top, 1), 1), 1)
        return round(float(np.mean([ids[top[i,0]] in set(mg["positives"][gq[i]]) for i in range(len(gq))])), 4)
    sh = torch.load("artifacts/v4_r2_smoke/shared_smoke.pt", map_location="cpu", weights_only=False)
    ind = torch.load("artifacts/v4_r2_smoke/independent_smoke.pt", map_location="cpu", weights_only=False)
    shared_guard = guard(emb(sh["shared_structure"]))
    ind_guards = [guard(emb(st)) for st in ind["ind_structure"]]
    p = Path("reports/v4_r2_smoke_seed42.json"); r = json.loads(p.read_text())
    r["shared_guard_hit1"] = shared_guard; r["independent_guard_hit1"] = ind_guards
    r["independent_guard_hit1_mean"] = round(float(np.mean(ind_guards)), 4)
    r["guard_recheck_note"] = "self-exclusion fixed; _eval_rank is not valid for scaffold guard"
    p.write_text(json.dumps(r, ensure_ascii=False, indent=2) + "\n")
    print("shared_guard", shared_guard, "ind_guards", ind_guards)


if __name__ == "__main__":
    main()
