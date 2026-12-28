#!/usr/bin/env python3
"""B4 adapter attempt: frozen GINE z0 head + linear adapters to image/joint-name spaces."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from chemretrieval.encoders.graph import GraphEncoderConfig, GraphFeaturizer, MolecularGraphEncoder
from chemretrieval.encoders.image import StructureImageEncoder
from chemretrieval.encoders.text import TextEncoder, featurize_texts
from chemretrieval.schema import MoleculeEntity
from chemretrieval.training.pretrain import embed_graphs


def _norm(a):
    a = a.astype(np.float32); return a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-12)


def _ridge(X, Y, lam=1e-3):
    # affine: add bias column
    Xa = np.c_[X, np.ones(len(X), np.float32)].astype(np.float32)
    A = Xa.T @ Xa + lam * np.eye(Xa.shape[1], dtype=np.float32)
    return np.linalg.solve(A, Xa.T @ Y).astype(np.float32)


def main() -> None:
    ents = [MoleculeEntity.from_dict(json.loads(l)) for l in Path("data/pubchem_100k/entities.jsonl").open()]
    ids = [e.entity_id for e in ents]; idx = {e: i for i, e in enumerate(ids)}
    v4 = json.loads(Path("data/pubchem_100k/splits_v4.json").read_text()); sp = v4["scaffold_split_v4"]
    tr = np.array([idx[e] for e in sp["train"]]); val = np.array([idx[e] for e in sp["val"]])
    z0 = _norm(np.load(".data_cache/v4_gine_super_seed42_emb.npy"))
    zsft = _norm(np.load(".data_cache/v4_b3_finetune_emb.npy"))
    out = {"name": "v4-b4-adapter-attempt-v1", "base_guard_same_scaffold_hit1": 0.8777,
           "note": "linear adapters from frozen GINE+SupCon z0; same-scaffold head uses z0 unchanged"}
    # image adapter -> B3 finetune embedding
    Wi = _ridge(z0[tr], zsft[tr]); ai = np.c_[z0, np.ones(len(z0), np.float32)] @ Wi; ai = _norm(ai)
    res_i = float(np.mean((ai * zsft).sum(1)[val]))
    # image embeddings from B3 finetune image tower
    ck3 = torch.load("artifacts/v4_image_alignment/finetune_seed42.pt", map_location="cpu", weights_only=False)
    img = StructureImageEncoder(output_dim=64, hidden_dim=96); img.load_state_dict(ck3["image_state"]); img.eval()
    u8 = np.load(".data_cache/v4_image64_u8.npy", mmap_mode="r"); zi = []
    with torch.no_grad():
        for st in range(0, len(ids), 512):
            x = torch.from_numpy((np.asarray(u8[st:st+512]).astype(np.float32)/255-.5)/.5).unsqueeze(1)
            zi.append(F.normalize(img(x), dim=-1).numpy())
    zi = _norm(np.concatenate(zi))
    name = {}; desc = {}
    for line in Path("data/pubchem_100k/modalities.jsonl").open():
        m = json.loads(line)
        if m["modality"] == "name": name[m["entity_id"]] = m["value"]
        elif m["modality"] == "description": desc[m["entity_id"]] = m["value"]
    # joint name space
    ckj = torch.load("artifacts/v4_joint_multimodal/joint_seed42.pt", map_location="cpu", weights_only=False)
    sj = MolecularGraphEncoder(GraphEncoderConfig(**ckj["structure_config"])); sj.load_state_dict(ckj["structure_state"]); sj.eval()
    graphs = GraphFeaturizer().featurize_entities(ents)
    zsj = _norm(embed_graphs(sj, graphs, batch_size=512).detach().cpu().numpy())
    tt = TextEncoder(input_dim=512, hidden_dim=96, output_dim=64); tt.load_state_dict(ckj["text_state"]); tt.eval()
    tf = featurize_texts([name[e] for e in ids], dim=512)
    with torch.no_grad(): ztj = _norm(F.normalize(tt(tf), dim=-1).numpy())
    Wn = _ridge(z0[tr], zsj[tr]); an = _norm(np.c_[z0, np.ones(len(z0), np.float32)] @ Wn)
    # eval helper
    from train_v4_joint_multimodal import _eval_rank
    ev = {}
    for d, q, c in (("structure_to_image", ai[val], zi), ("image_to_structure", zi[np.array([idx[e] for e in json.loads(Path("data/eval_v4/image_to_structure_val.json").read_text())["query_ids"]])], ai),
                    ("structure_to_name", an[val], ztj), ("name_to_structure", ztj[np.array([idx[e] for e in json.loads(Path("data/eval_v4/name_to_structure_val.json").read_text())["query_ids"]])], an)):
        m = json.loads(Path(f"data/eval_v4/{d}_val.json").read_text())
        ev[d] = _eval_rank(q, c, m["query_ids"], m["positives"], ids)
    out["image_adapter"] = {"cos_to_target_val": round(res_i, 4), **ev["structure_to_image"], "reverse": ev["image_to_structure"]}
    out["name_adapter"] = {"structure_to_name": ev["structure_to_name"], "name_to_structure": ev["name_to_structure"]}
    # Use existing B2 descriptions for six-direction macro (same z0 base)
    b2 = json.loads(Path("reports/v4_text_alignment_val.json").read_text())["variants"]["description"]["val"]
    ev["structure_to_description"] = b2["structure_to_description"]; ev["description_to_structure"] = b2["description_to_structure"]
    # macro over six
    dirs = ["structure_to_name", "name_to_structure", "structure_to_description", "description_to_structure", "structure_to_image", "image_to_structure"]
    vals = [ev[d]["hit@1"] for d in dirs]
    out["six_direction_macro_R1"] = round(float(np.mean(vals)), 4); out["directions"] = {d: ev[d]["hit@1"] for d in dirs}
    out["dual_tower_frozen_baseline_macro"] = round(float(np.mean([.0234,.0414,.0108,.0138,.0015,.0016])),4)
    Path("reports/v4_b4_adapter_experiment.json").write_text(json.dumps(out, ensure_ascii=False, indent=2)+"\n")
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
