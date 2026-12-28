#!/usr/bin/env python3
"""R3 image paired check: original vs 160/128 re-render for the same 1000 molecules."""

from __future__ import annotations

import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate_v4_image_styles import _render, _to_tensor
from chemretrieval.encoders.image import StructureImageEncoder
from chemretrieval.schema import MoleculeEntity


def _norm(a):
    a = a.astype(np.float32); return a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-12)


def main():
    t0 = time.time()
    ents = [MoleculeEntity.from_dict(json.loads(l)) for l in Path("data/pubchem_100k/entities.jsonl").open()]
    ids = [e.entity_id for e in ents]; idx = {e: i for i, e in enumerate(ids)}
    val = json.loads(Path("data/eval_v4/image_to_structure_val.json").read_text())["query_ids"]
    qids = random.Random(20261225).sample(val, 1000); qi = np.array([idx[e] for e in qids])
    smiles = [ents[idx[e]].canonical_smiles for e in qids]
    u8 = np.load(".data_cache/v4_image64_u8.npy", mmap_mode="r"); orig = np.asarray(u8[qi])
    arrays = {"original_160": orig,
              "rdkit_default_160": np.stack([_render(s, 160) for s in smiles]),
              "rdkit_default_128": np.stack([_render(s, 128) for s in smiles])}
    ck = torch.load("artifacts/v4_image_alignment/finetune_seed42.pt", map_location="cpu", weights_only=False)
    im = StructureImageEncoder(output_dim=64, hidden_dim=96); im.load_state_dict(ck["image_state"]); im.eval()
    zs = _norm(np.load(".data_cache/v4_b3_finetune_emb.npy"))
    with torch.no_grad():
        embs = {}
        for k, a in arrays.items(): embs[k] = _norm(F.normalize(im(_to_tensor(a)), dim=-1).numpy())
    out = {"name": "v4-r3-image-paired-check-v1", "subset_n": 1000, "seed": 20261225,
           "preprocessing": "PIL convert L -> resize(64,64) uint8 -> x/255-.5/.5 -> image tensor",
           "model": "B3 finetune seed42", "variants": {}}
    for k, emb in embs.items():
        arr = arrays[k]
        sim = emb @ zs.T
        truth = sim[np.arange(len(qi)), qi]
        rank = (sim > truth[:, None]).sum(1) + 1
        cos_orig = (emb * embs["original_160"]).sum(1)
        out["variants"][k] = {
            "hit@1": round(float((rank == 1).mean()), 4),
            "hit@5": round(float((rank <= 5).mean()), 4),
            "median_rank": round(float(np.median(rank)), 1), "mean_rank": round(float(rank.mean()), 1),
            "mean_cos_to_original_embedding": round(float(cos_orig.mean()), 4),
            "mean_abs_pixel_diff": round(float(np.abs(arr.astype(np.int16) - orig.astype(np.int16)).mean()), 4),
            "fraction_pixels_different": round(float((arr != orig).mean()), 4),
        }
    out["seconds"] = round(time.time()-t0, 1)
    Path("reports/v4_r3_image_paired_check.json").write_text(json.dumps(out, ensure_ascii=False, indent=2)+"\n")
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
