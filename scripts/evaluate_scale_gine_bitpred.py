#!/usr/bin/env python3
"""Evaluate predicted Morgan bits from the GINE bit-prediction head."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

from chemretrieval.encoders.graph import GraphEncoderConfig, GraphFeaturizer, MolecularGraphEncoder
from chemretrieval.fingerprints import MorganEncoder
from chemretrieval.schema import MoleculeEntity
from chemretrieval.training.pretrain import embed_graphs

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate_scale_gine_tanimoto_relevance import threshold_hits  # noqa: E402


def main():
    ents = [MoleculeEntity.from_dict(json.loads(l)) for l in Path("data/pubchem_100k/entities.jsonl").open()]
    ids = [e.entity_id for e in ents]; idx = {e: i for i, e in enumerate(ids)}
    splits = json.loads(Path("data/pubchem_100k/splits.json").read_text())
    sc = splits["scaffold_by_entity"]; code = {s: i for i, s in enumerate(sorted(set(sc.values())))}
    labels = np.array([code[sc[e]] for e in ids]); counts = np.bincount(labels)
    q = np.array([idx[e] for e in splits["entity_split"]["val"]]); q = q[counts[labels[q]] - 1 > 0]
    graphs = GraphFeaturizer().featurize_entities(ents)
    fp = MorganEncoder().encode_entities(ents).astype(np.float32); fsum = fp.sum(1)
    ck = torch.load("artifacts/scale_gine_bitpred/entity_level_seed42_e2.pt", map_location="cpu", weights_only=False)
    model = MolecularGraphEncoder(GraphEncoderConfig(**ck["model_config"])); model.load_state_dict(ck["state_dict"])
    dim = model.config.hidden_dim
    head = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, 256), nn.GELU(), nn.Linear(256, 2048))
    head.load_state_dict(ck["head_state_dict"]); head.eval()
    z = embed_graphs(model, graphs, batch_size=512).detach().cpu().numpy()
    with torch.no_grad():
        probs = torch.sigmoid(head(torch.from_numpy(z))).numpy()
    pbin = (probs >= 0.5).astype(np.float32)
    psum = pbin.sum(1)
    out = {"name": "gine-bitpred-eval-v1", "val_query_count": len(q)}
    # accuracy of predicted bits vs true fingerprints
    out["bit_accuracy"] = float((pbin == fp).mean())
    out["bit_f1"] = float(2 * ((pbin * fp).sum()) / max(1.0, pbin.sum() + fp.sum()))
    def pred_sim(st, en):
        inter = fp[q[st:en]] @ pbin.T
        union = fsum[q[st:en], None] + psum[None, :] - inter
        return np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)
    h = threshold_hits(q, pred_sim, fp[q], fsum[q], pbin, psum, thresholds=(0.7, 0.8))[0]
    out["predicted_tanimoto_threshold"] = {t: {k: round(float(v.mean()), 4) for k, v in d.items()} for t, d in h.items()}
    print(json.dumps(out, indent=2))
    Path("reports/scale_gine_bitpred_eval.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
