#!/usr/bin/env python3
"""Post-freeze V4 GINE+SupCon seeded baseline on scaffold_split_v4.test."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

from chemretrieval.encoders.graph import GraphEncoderConfig, GraphFeaturizer, MolecularGraphEncoder
from chemretrieval.schema import MoleculeEntity
from chemretrieval.training.pretrain import embed_graphs

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_scale_graph import evaluate_embedding_split  # noqa: E402


def main() -> None:
    ents = [MoleculeEntity.from_dict(json.loads(l)) for l in Path("data/pubchem_100k/entities.jsonl").open()]
    ids = [e.entity_id for e in ents]; idx = {e: i for i, e in enumerate(ids)}
    v4 = json.loads(Path("data/pubchem_100k/splits_v4.json").read_text())
    sp = v4["scaffold_split_v4"]; sc = v4["scaffold_by_entity"]
    code = {s: i for i, s in enumerate(sorted(set(sc.values())))}
    labels = np.array([code[sc[e]] for e in ids], dtype=np.int32)
    test_idx = np.array([idx[e] for e in sp["test"]], dtype=np.int64)
    graphs = GraphFeaturizer().featurize_entities(ents)
    runs = []
    for seed in (42, 43, 44):
        ck = torch.load(f"artifacts/v4_gine_super/v4_scaffold_pretrained_seed{seed}_e5.pt",
                        map_location="cpu", weights_only=False)
        model = MolecularGraphEncoder(GraphEncoderConfig()); model.load_state_dict(ck["state_dict"])
        z = embed_graphs(model, graphs, batch_size=512).detach().cpu().numpy()
        ev = evaluate_embedding_split("v4_scaffold_test", test_idx, labels, z)
        assert ev["eligible_query_count"] == 8019
        runs.append({"seed": seed, **{k: ev[k] for k in ("eligible_query_count", "hit@1", "hit@5", "hit@10", "mrr@10")}})
        print(seed, ev["hit@1"], ev["hit@10"], flush=True)
    out = {"name": "v4-gine-super-test-v1", "seeds": runs,
           "hit@1_mean": round(float(np.mean([r["hit@1"] for r in runs])), 6),
           "hit@1_sd": round(float(np.std([r["hit@1"] for r in runs], ddof=1)), 6),
           "morgan_test_hit@1": 0.717671,
           "protocol": "reports/v4_evaluation_protocol.json"}
    Path("reports/v4_gine_super_test.json").write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
