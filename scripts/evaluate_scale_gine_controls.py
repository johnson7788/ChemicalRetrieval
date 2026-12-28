#!/usr/bin/env python3
"""Control comparisons: untrained GINE, pretrained GINE val, random-init SupCon test."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

from chemretrieval.encoders.graph import GraphEncoderConfig, GraphFeaturizer, MolecularGraphEncoder
from chemretrieval.schema import MoleculeEntity
from chemretrieval.training.pretrain import embed_graphs, seed_everything

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_scale_graph import evaluate_embedding_split  # noqa: E402


def load_model(path):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    model = MolecularGraphEncoder(GraphEncoderConfig(**ck["model_config"]))
    model.load_state_dict(ck["state_dict"])
    return model


def main():
    ents = [MoleculeEntity.from_dict(json.loads(l)) for l in Path("data/pubchem_100k/entities.jsonl").open()]
    ids = [e.entity_id for e in ents]
    idx = {e: i for i, e in enumerate(ids)}
    splits = json.loads(Path("data/pubchem_100k/splits.json").read_text())
    sc = splits["scaffold_by_entity"]
    code = {s: i for i, s in enumerate(sorted(set(sc.values())))}
    labels = np.array([code[sc[e]] for e in ids], dtype=np.int32)
    graphs = GraphFeaturizer().featurize_entities(ents)
    out = {"name": "scale-gine-controls-v1", "protocols": {}}
    seed_everything(42)
    untrained = MolecularGraphEncoder(GraphEncoderConfig())
    z_untrained = embed_graphs(untrained, graphs, batch_size=512).detach().cpu().numpy()
    for scope, sk in (("entity_level", "entity_split"), ("scaffold_level", "scaffold_split")):
        sp = splits[sk]
        val_idx = np.array([idx[e] for e in sp["val"]], dtype=np.int64)
        test_idx = np.array([idx[e] for e in sp["test"]], dtype=np.int64)
        p = {}
        p["untrained_gine_test"] = evaluate_embedding_split(scope + "_untrained_test", test_idx, labels, z_untrained)
        p["untrained_gine_val"] = evaluate_embedding_split(scope + "_untrained_val", val_idx, labels, z_untrained)
        pretrained_val = []
        for seed in (42, 43, 44):
            m = load_model(f"artifacts/scale_graph/{scope}_seed{seed}.pt")
            z = embed_graphs(m, graphs, batch_size=512).detach().cpu().numpy()
            pretrained_val.append(evaluate_embedding_split(f"{scope}_pretrain_val_s{seed}", val_idx, labels, z))
        p["pretrained_gine_val_mean"] = {
            k: round(float(np.mean([x[k] for x in pretrained_val])), 6)
            for k in ("hit@1", "hit@5", "hit@10", "mrr@10")
        }
        r = json.loads(Path(f"reports/scale_gine_super_random_{scope}_seed42.json").read_text())
        m = load_model(r["checkpoint"])
        z = embed_graphs(m, graphs, batch_size=512).detach().cpu().numpy()
        p["random_init_supcon_test_seed42"] = evaluate_embedding_split(scope + "_random_supcon_test", test_idx, labels, z)
        p["random_init_supcon_val_seed42"] = r["val"]
        out["protocols"][scope] = p
        print(scope, "untrained", p["untrained_gine_test"]["hit@1"], "pre_val", p["pretrained_gine_val_mean"]["hit@1"],
              "rand_sup_test", p["random_init_supcon_test_seed42"]["hit@1"], flush=True)
    Path("reports/scale_gine_controls.json").write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n")
    print("wrote reports/scale_gine_controls.json")


if __name__ == "__main__":
    main()
