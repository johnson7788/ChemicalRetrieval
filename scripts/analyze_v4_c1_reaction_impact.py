#!/usr/bin/env python3
"""C1: V4 reaction baseline impact/overlap analysis."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from chemretrieval.encoders.graph import GraphEncoderConfig, GraphFeaturizer, MolecularGraphEncoder
from chemretrieval.encoders.reaction import ReactionEncoderConfig, ReactionMatchingModel
from chemretrieval.schema import MoleculeEntity
from chemretrieval.training.pretrain import embed_graphs


def _norm(a):
    a = a.astype(np.float32)
    return a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-12)


def main() -> None:
    ents = [MoleculeEntity.from_dict(json.loads(l)) for l in Path("data/pubchem_100k/entities.jsonl").open()]
    ids = [e.entity_id for e in ents]; idx = {e: i for i, e in enumerate(ids)}
    ent_smi = {e.canonical_smiles for e in ents}
    ck = torch.load("artifacts/v4_reaction_baseline/reaction_seed42.pt", map_location="cpu", weights_only=False)
    rc = ReactionEncoderConfig(**ck["reaction_config"]); gc = GraphEncoderConfig(**ck["graph_config"])
    model = ReactionMatchingModel(MolecularGraphEncoder(gc), rc); model.load_state_dict(ck["state_dict"]); model.eval()
    reps = json.loads(Path("reports/v4_reaction_baseline.json").read_text())["dataset"]
    # overlap metrics via actual reaction JSONL and split
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from chemretrieval.reaction_data import load_reaction_seed
    seed = load_reaction_seed("data/reactions/ord_50k", featurize=False)
    s4 = json.loads(Path("data/reactions/ord_50k/splits_v4.json").read_text())["reaction_id"]
    all_mols = {s for r in seed.reactions for s in r.reactants + r.products}
    in100 = all_mols & ent_smi
    trids = set(s4["train"]); trreactions = [r for r in seed.reactions if r.reaction_id in trids]
    ntr_mol = {s for r in trreactions for s in r.reactants + r.products}
    train_any_hit = sum(any(s in ent_smi for s in r.reactants + r.products) for r in trreactions)
    overlap = {"n_ord_unique_molecules": len(all_mols), "n_in_100k": len(in100),
               "frac_ord_in_100k": round(len(in100)/len(all_mols), 4),
               "n_train_reactions": len(trreactions),
               "n_train_reactions_touching_100k": train_any_hit,
               "frac_train_touching_100k": round(train_any_hit/len(trreactions), 4),
               "n_train_unique_products": reps["n_train_unique_products"]}
    # same-scaffold impact on reaction-trained molecule encoder
    graphs = GraphFeaturizer().featurize_entities(ents)
    zr = _norm(embed_graphs(model.molecule_encoder, graphs, batch_size=512).detach().cpu().numpy())
    sc = json.loads(Path("data/pubchem_100k/splits_v4.json").read_text())["scaffold_split_v4"]; val = np.array([idx[e] for e in sc["val"]])
    man = json.loads(Path("data/eval_v4/structure_to_structure_scaffold_val.json").read_text()); qs = list(man["positives"]); qi = np.array([idx[e] for e in qs])
    h = {k: np.zeros(len(qs), np.float32) for k in (1, 5, 10)}; rr = np.zeros(len(qs), np.float32)
    for st in range(0, len(qi), 128):
        sim = zr[qi[st:st+128]] @ zr.T; sim[np.arange(len(sim)), qi[st:st+128]] = -1
        top = np.argpartition(-sim, 9, axis=1)[:, :10]
        top = np.take_along_axis(top, np.argsort(-np.take_along_axis(sim, top, 1), 1), 1)
        for i in range(len(top)):
            pos = set(man["positives"][qs[st+i]]); rel = np.array([ids[t] in pos for t in top[i]])
            for k in (1, 5, 10): h[k][st+i] = rel[:k].any()
            rr[st+i] = 1 / (np.argmax(rel) + 1) if rel.any() else 0
    out = {"name": "v4-c1-reaction-impact-v1", "overlap": overlap,
           "same_scaffold_after_reaction_training": {"hit@1": round(float(h[1].mean()), 4),
                                                     "hit@5": round(float(h[5].mean()), 4),
                                                     "hit@10": round(float(h[10].mean()), 4),
                                                     "mrr@10": round(float(rr.mean()), 4), "n": len(qs)},
           "gine_sup_before_hit@1": 0.8777}
    Path("reports/v4_c1_reaction_impact.json").write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
