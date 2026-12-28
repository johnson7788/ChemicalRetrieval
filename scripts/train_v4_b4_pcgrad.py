#!/usr/bin/env python3
"""B4 PCGrad attempt: project conflicting image-name and scaffold SupCon gradients."""

from __future__ import annotations

import json
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_v4_joint_multimodal import _eval_all, _imgs
from chemretrieval.encoders.graph import GraphEncoderConfig, GraphFeaturizer, MolecularGraphEncoder, collate_graphs
from chemretrieval.encoders.image import StructureImageEncoder
from chemretrieval.encoders.text import TextEncoder, featurize_texts
from chemretrieval.schema import MoleculeEntity
from chemretrieval.training.losses import symmetric_infonce
from chemretrieval.training.multitask import supervised_contrastive_loss


def main() -> None:
    t0 = time.time()
    ents = [MoleculeEntity.from_dict(json.loads(l)) for l in Path("data/pubchem_100k/entities.jsonl").open()]
    ids = [e.entity_id for e in ents]; idx = {e: i for i, e in enumerate(ids)}
    v4 = json.loads(Path("data/pubchem_100k/splits_v4.json").read_text()); sp = v4["scaffold_split_v4"]
    tr = np.array([idx[e] for e in sp["train"]]); val = np.array([idx[e] for e in sp["val"]])
    sc = v4["scaffold_by_entity"]; code = {s: i for i, s in enumerate(sorted(set(sc.values())))}
    labels = np.array([code[sc[e]] for e in ids], dtype=np.int64)
    names = {}
    for line in Path("data/pubchem_100k/modalities.jsonl").open():
        m = json.loads(line)
        if m["modality"] == "name": names[m["entity_id"]] = m["value"]
    tf = featurize_texts([names[e] for e in ids], dim=512)
    images = np.load(".data_cache/v4_image64_u8.npy", mmap_mode="r")
    graphs = GraphFeaturizer().featurize_entities(ents)
    ck3 = torch.load("artifacts/v4_image_alignment/finetune_seed42.pt", map_location="cpu", weights_only=False)
    ck2 = torch.load("artifacts/v4_text_alignment/name_seed42.pt", map_location="cpu", weights_only=False)
    structure = MolecularGraphEncoder(GraphEncoderConfig(**ck3["structure_config"])); structure.load_state_dict(ck3["structure_state"])
    image = StructureImageEncoder(output_dim=64, hidden_dim=96); image.load_state_dict(ck3["image_state"])
    text = TextEncoder(input_dim=512, hidden_dim=96, output_dim=64); text.load_state_dict(ck2["state_dict"])
    before = _eval_all(structure, image, text, graphs, images, tf, ents, ids, idx, val)
    print("before", before, flush=True)
    params = list(structure.parameters()) + list(image.parameters()) + list(text.parameters())
    opt = torch.optim.AdamW(params, lr=1e-4, weight_decay=1e-4)
    groups = defaultdict(list)
    for i in tr: groups[int(labels[i])].append(int(i))
    groups = {k: v for k, v in groups.items() if len(v) >= 2}; gl = list(groups.values())
    rng = random.Random(42 + 444); hist = []
    for ep in range(3):
        structure.train(); image.train(); text.train(); es = time.time(); losses = []
        perm = torch.randperm(len(tr)).numpy()
        for st in range(0, len(perm), 512):
            bi = tr[perm[st:st+512]]
            zs = F.normalize(structure(collate_graphs([graphs[i] for i in bi]))["mol_embedding"], dim=-1)
            zi = F.normalize(image(_imgs(np.asarray(images[bi]))), dim=-1)
            zt = F.normalize(text(tf[bi]), dim=-1)
            l_mm = symmetric_infonce(zs @ zi.T, temperature=.07) + symmetric_infonce(zs @ zt.T, temperature=.07)
            anchors = []; poss = []
            for _ in range(128):
                mem = gl[rng.randrange(len(gl))]; a = rng.choice(mem); p = rng.choice(mem)
                while p == a and len(mem) > 1: p = rng.choice(mem)
                anchors.append(a); poss.append(p)
            sb = anchors + poss
            zsup = F.normalize(structure(collate_graphs([graphs[i] for i in sb]))["mol_embedding"], dim=-1)
            l_sc = supervised_contrastive_loss(zsup, torch.tensor(labels[sb]), temperature=.1)
            gmm = torch.autograd.grad(l_mm, params, retain_graph=True, allow_unused=True)
            gsc = torch.autograd.grad(l_sc, params, retain_graph=False, allow_unused=True)
            for p, a, b in zip(params, gmm, gsc):
                if a is None and b is None: p.grad = None; continue
                if a is None: p.grad = b; continue
                if b is None: p.grad = a; continue
                dot = (a * b).sum()
                if dot < 0:
                    a0, b0 = a.clone(), b.clone()
                    a = a0 - (dot / (b0.norm() ** 2 + 1e-12)) * b0
                    b = b0 - (dot / (a0.norm() ** 2 + 1e-12)) * a0
                p.grad = 0.5 * (a + b)
            torch.nn.utils.clip_grad_norm_(params, 5.0); opt.step(); losses.append(float(l_mm.detach() + l_sc.detach()))
        hist.append({"epoch": ep + 1, "loss": float(np.mean(losses)), "seconds": round(time.time()-es, 1)}); print(hist[-1], flush=True)
    after = _eval_all(structure, image, text, graphs, images, tf, ents, ids, idx, val)
    print("after", after, flush=True)
    out = {"name": "v4-b4-pcgrad-v1", "before": before, "after": after, "history": hist}
    Path("reports/v4_b4_pcgrad_val.json").write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
