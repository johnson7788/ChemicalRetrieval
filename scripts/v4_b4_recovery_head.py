#!/usr/bin/env python3
"""B4: post-hoc recovery head h(z_sft) -> z0 to restore scaffold geometry while image head stays z_sft."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def _norm(a):
    a = a.astype(np.float32); return a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-12)


def main() -> None:
    sp = json.loads(Path("data/pubchem_100k/splits_v4.json").read_text())["scaffold_split_v4"]
    ids = [json.loads(l)["entity_id"] for l in Path("data/pubchem_100k/entities.jsonl").open()]
    idx = {e: i for i, e in enumerate(ids)}
    tr = np.array([idx[e] for e in sp["train"]]); val = np.array([idx[e] for e in sp["val"]])
    z0 = torch.from_numpy(_norm(np.load(".data_cache/v4_gine_super_seed42_emb.npy")))
    zsft = torch.from_numpy(_norm(np.load(".data_cache/v4_b3_finetune_emb.npy")))
    torch.manual_seed(42)
    h = nn.Sequential(nn.LayerNorm(64), nn.Linear(64, 128), nn.GELU(), nn.Linear(128, 64))
    nn.init.zeros_(h[-1].weight); nn.init.zeros_(h[-1].bias)
    opt = torch.optim.AdamW(h.parameters(), lr=1e-3, weight_decay=1e-4)
    ztr = zsft[torch.from_numpy(tr)]; t0tr = z0[torch.from_numpy(tr)]
    zva = zsft[torch.from_numpy(val)]; t0va = z0[torch.from_numpy(val)]
    hist = []
    for ep in range(1, 201):
        h.train(); opt.zero_grad()
        out = F.normalize(ztr + h(ztr), dim=-1); loss = (1 - (out * t0tr).sum(1)).mean()
        loss.backward(); opt.step()
        if ep % 50 == 0:
            h.eval()
            with torch.no_grad(): cv = float((F.normalize(zva + h(zva), dim=-1) * t0va).sum(1).mean())
            hist.append({"epoch": ep, "loss": round(float(loss), 4), "val_cos": round(cv, 4)}); print(hist[-1], flush=True)
    h.eval()
    with torch.no_grad(): zh = F.normalize(zsft + h(zsft), dim=-1).numpy()
    # write embeddings so eval can reuse _eval_rank
    np.save(".data_cache/v4_b4_recovery_head_emb.npy", zh)
    import sys; sys.path.insert(0, str(Path(__file__).resolve().parent))
    from train_v4_joint_multimodal import _eval_rank
    ev = {}
    from chemretrieval.encoders.text import TextEncoder, featurize_texts
    tck = torch.load("artifacts/v4_text_alignment/name_seed42.pt", map_location="cpu", weights_only=False)
    tx = TextEncoder(input_dim=512, hidden_dim=96, output_dim=64); tx.load_state_dict(tck["state_dict"]); tx.eval()
    nm = {}
    for l in Path("data/pubchem_100k/modalities.jsonl").open():
        m = json.loads(l)
        if m["modality"] == "name": nm[m["entity_id"]] = m["value"]
    tf = featurize_texts([nm[e] for e in ids], dim=512)
    with torch.no_grad(): zt = _norm(F.normalize(tx(tf), dim=-1).numpy())
    # same-scaffold
    ms = json.loads(Path("data/eval_v4/structure_to_structure_scaffold_val.json").read_text())
    qs = list(ms["positives"]); qi = np.array([idx[e] for e in qs]); sim = zh[qi] @ zh.T
    sim[np.arange(len(qi)), qi] = -1
    top = np.argpartition(-sim, 9, axis=1)[:, :10]
    top = np.take_along_axis(top, np.argsort(-np.take_along_axis(sim, top, 1), 1), 1)
    h1 = np.array([ids[top[i,0]] in set(ms["positives"][qs[i]]) for i in range(len(qs))], np.float32)
    ev["structure_to_structure_scaffold"] = {"hit@1": round(float(h1.mean()), 4)}
    for d in ("structure_to_name", "name_to_structure"):
        m = json.loads(Path(f"data/eval_v4/{d}_val.json").read_text())
        if d == "structure_to_name": ev[d] = _eval_rank(zh[val], zt, m["query_ids"], m["positives"], ids)
        else: ev[d] = _eval_rank(zt[np.array([idx[e] for e in m["query_ids"]])], zh, m["query_ids"], m["positives"], ids)
    # image retained from B3: use stored val metrics
    out = {"name": "v4-b4-recovery-head-v1", "history": hist, "after": ev,
           "image_retained_from_B3": {"structure_to_image": 0.1326, "image_to_structure": 0.1168},
           "note": "same-scaffold/name use h(z_sft); image uses z_sft (same encoder, task head)"}
    Path("reports/v4_b4_recovery_head.json").write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
