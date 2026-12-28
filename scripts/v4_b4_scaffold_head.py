#!/usr/bin/env python3
"""B4: direct scaffold SupCon head on frozen B3 z_sft (no regression to z0)."""

from __future__ import annotations

import json
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from chemretrieval.training.losses import symmetric_infonce
from chemretrieval.training.multitask import supervised_contrastive_loss


def main() -> None:
    ids = [json.loads(l)["entity_id"] for l in Path("data/pubchem_100k/entities.jsonl").open()]
    idx = {e: i for i, e in enumerate(ids)}
    v4 = json.loads(Path("data/pubchem_100k/splits_v4.json").read_text()); sp = v4["scaffold_split_v4"]
    sc = v4["scaffold_by_entity"]; code = {s: i for i, s in enumerate(sorted(set(sc.values())))}
    labels = np.array([code[sc[e]] for e in ids], dtype=np.int64)
    zs = torch.from_numpy(np.load(".data_cache/v4_b3_finetune_emb.npy").astype(np.float32))
    tr = np.array([idx[e] for e in sp["train"]]); val = np.array([idx[e] for e in sp["val"]])
    groups = defaultdict(list)
    for i in tr: groups[int(labels[i])].append(int(i))
    groups = {k: v for k, v in groups.items() if len(v) >= 2}; gl = list(groups.values())
    ms = json.loads(Path("data/eval_v4/structure_to_structure_scaffold_val.json").read_text())
    qs = list(ms["positives"]); qi = np.array([idx[e] for e in qs])
    pos_sets = [set(ms["positives"][q]) for q in qs]
    def eval_h(h):
        h.eval()
        with torch.no_grad(): zh = F.normalize(h(zs), dim=-1).numpy()
        hit = np.zeros(len(qi), np.float32)
        for st in range(0, len(qi), 128):
            sim = zh[qi[st:st+128]] @ zh.T; sim[np.arange(len(sim)), qi[st:st+128]] = -1
            top = sim.argmax(1); hit[st:st+len(top)] = [ids[t] in pos_sets[st+i] for i,t in enumerate(top)]
        return float(hit.mean()), zh
    torch.manual_seed(42); rng = random.Random(4242)
    h = nn.Sequential(nn.LayerNorm(64), nn.Linear(64, 256), nn.GELU(), nn.Dropout(0.1), nn.Linear(256, 64))
    opt = torch.optim.AdamW(h.parameters(), lr=1e-3, weight_decay=1e-4)
    hist = []; best = (0, None)
    for ep in range(1, 51):
        h.train(); losses = []; p = torch.randperm(len(tr)).numpy()
        for step in range(len(gl) // 256 + 1):
            anchors = []; poss = []
            for _ in range(256):
                mem = gl[rng.randrange(len(gl))]; a = rng.choice(mem); b = rng.choice(mem)
                while b == a and len(mem) > 1: b = rng.choice(mem)
                anchors.append(a); poss.append(b)
            sb = anchors + poss
            z = F.normalize(h(zs[sb]), dim=-1)
            loss = supervised_contrastive_loss(z, torch.tensor(labels[sb]), temperature=.1)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); losses.append(float(loss))
        hv, _ = eval_h(h); hist.append({"epoch": ep, "loss": round(float(np.mean(losses)), 3), "val_hit1": round(hv, 4)})
        print(hist[-1], flush=True)
        if hv > best[0]: best = (hv, ep)
    hv, zh = eval_h(h)
    out = {"name": "v4-b4-scaffold-head-v1", "history": hist, "best_val_hit1": round(best[0], 4),
           "best_epoch": best[1], "after": {"same_scaffold_hit1": round(hv, 4),
           "image_retained_from_B3": {"structure_to_image": .1326, "image_to_structure": .1168}}}
    np.save(".data_cache/v4_b4_scaffold_head_emb.npy", zh)
    Path("reports/v4_b4_scaffold_head.json").write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n")
    print(out)


if __name__ == "__main__":
    main()
