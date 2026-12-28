#!/usr/bin/env python3
"""R3 image multi-resolution augmentation control: original-only vs original+128 rerender."""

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
from chemretrieval.training.losses import symmetric_infonce


def _norm(a):
    a = a.astype(np.float32); return a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-12)


def main():
    t0 = time.time()
    ents = [MoleculeEntity.from_dict(json.loads(l)) for l in Path("data/pubchem_100k/entities.jsonl").open()]
    ids = [e.entity_id for e in ents]; idx = {e: i for i, e in enumerate(ids)}
    tr = np.array([idx[e] for e in json.loads(Path("data/pubchem_100k/splits_v4.json").read_text())["scaffold_split_v4"]["train"]])
    u8 = np.load(".data_cache/v4_image64_u8.npy", mmap_mode="r")
    path = Path(".data_cache/v4_image64_128_u8_train.npy")
    if path.exists():
        a128 = np.load(path, mmap_mode="r")
    else:
        a128 = np.lib.format.open_memmap(path, mode="w+", dtype=np.uint8, shape=(len(tr), 64, 64))
        for i in range(len(tr)):
            a128[i] = _render(ents[tr[i]].canonical_smiles, 128)
            if i % 10000 == 0: print("render", i, round(time.time()-t0,1), flush=True)
        a128.flush()
    print("rendered/reused", round(time.time()-t0,1), flush=True)
    zs = _norm(np.load(".data_cache/v4_b3_finetune_emb.npy"))
    ck = torch.load("artifacts/v4_image_alignment/finetune_seed42.pt", map_location="cpu", weights_only=False)
    base_state = ck["image_state"]
    val = json.loads(Path("data/eval_v4/image_to_structure_val.json").read_text())["query_ids"]
    qids = random.Random(20261225).sample(val, 1000); qi = np.array([idx[e] for e in qids])
    orig_val = np.asarray(u8[qi]); a128_val = np.stack([_render(ents[i].canonical_smiles, 128) for i in qi])

    def eval_variant(model):
        out = {}
        with torch.no_grad():
            for k, ar in (("orig", orig_val), ("rerender128", a128_val)):
                e = _norm(F.normalize(model(_to_tensor(ar)), dim=-1).numpy())
                sim = e @ zs.T; tr_ = sim[np.arange(len(qi)), qi]; rank = (sim > tr_[:, None]).sum(1)+1
                out[k] = {"hit@1": round(float((rank == 1).mean()),4), "hit@5": round(float((rank<=5).mean()),4),
                          "median_rank": round(float(np.median(rank)),1)}
        return out

    def train(aug):
        model = StructureImageEncoder(output_dim=64, hidden_dim=96); model.load_state_dict(base_state); model.train()
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4); hist = []
        rng = np.random.default_rng(42)
        for ep in range(5):
            perm = torch.randperm(len(tr)).numpy(); losses=[]; es=time.time()
            for st in range(0, len(perm), 512):
                bi = perm[st:st+512]; x = np.asarray(u8[tr[bi]]).copy()
                if aug:
                    mask = rng.random(len(bi)) < .5
                    x[mask] = np.asarray(a128[bi[mask]])
                zq = F.normalize(model(_to_tensor(x)), dim=-1)
                zb = torch.from_numpy(zs[tr[bi]])
                loss = symmetric_infonce(zq @ zb.T, temperature=.07)
                opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); losses.append(float(loss))
            hist.append({"epoch":ep+1,"loss":round(float(np.mean(losses)),4),"seconds":round(time.time()-es,1)})
            print("aug" if aug else "control", ep+1, hist[-1], flush=True)
        model.eval(); ev = eval_variant(model)
        print("eval", aug, ev, flush=True)
        return model, hist, ev
    cm, ch, ce = train(False); am, ah, ae = train(True)
    out = {"name": "v4-r3-image-multi-resolution-v1",
           "subset_n": 1000, "subset_seed": 20261225,
           "setting": "frozen z_sft; image tower from B3 finetune; 5 epochs; same steps",
           "control": {"history": ch, "eval": ce},
           "multi_resolution_aug": {"history": ah, "eval": ae, "sampling":"50% original64 + 50% RDKit128 rerender per batch"},
           "seconds": round(time.time()-t0,1)}
    Path("reports/v4_r3_image_multi_res.json").write_text(json.dumps(out, ensure_ascii=False, indent=2)+"\n")
    Path("artifacts/v4_r3").mkdir(exist_ok=True)
    torch.save({"image_state": cm.state_dict()}, "artifacts/v4_r3/image_control.pt")
    torch.save({"image_state": am.state_dict()}, "artifacts/v4_r3/image_multi_res.pt")
    print("wrote", round(time.time()-t0,1))


if __name__ == "__main__":
    main()
