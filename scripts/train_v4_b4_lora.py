#!/usr/bin/env python3
"""B4 LoRA retry: frozen GINE+SupCon with low-rank in-layer adapters."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_v4_joint_multimodal import _eval_all, _imgs  # noqa: E402
from chemretrieval.encoders.graph import GraphEncoderConfig, GraphFeaturizer, MolecularGraphEncoder, collate_graphs
from chemretrieval.encoders.image import StructureImageEncoder
from chemretrieval.encoders.text import TextEncoder, featurize_texts
from chemretrieval.schema import MoleculeEntity
from chemretrieval.training.losses import symmetric_infonce


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, rank: int = 4):
        super().__init__()
        self.base = base
        for p in base.parameters(): p.requires_grad_(False)
        self.A = nn.Parameter(torch.empty(rank, base.in_features))
        self.B = nn.Parameter(torch.zeros(base.out_features, rank))
        nn.init.kaiming_uniform_(self.A, a=5 ** 0.5)
        self.scale = 1.0 / rank

    def forward(self, x):
        return self.base(x) + (x @ self.A.T @ self.B.T) * self.scale


def add_lora(module: nn.Module, rank=4) -> None:
    for name, child in list(module.named_children()):
        if isinstance(child, nn.Linear):
            setattr(module, name, LoRALinear(child, rank))
        else:
            add_lora(child, rank)


def main() -> None:
    t0 = time.time()
    ents = [MoleculeEntity.from_dict(json.loads(l)) for l in Path("data/pubchem_100k/entities.jsonl").open()]
    ids = [e.entity_id for e in ents]; idx = {e: i for i, e in enumerate(ids)}
    v4 = json.loads(Path("data/pubchem_100k/splits_v4.json").read_text()); sp = v4["scaffold_split_v4"]
    tr = np.array([idx[e] for e in sp["train"]]); val = np.array([idx[e] for e in sp["val"]])
    names = {}
    for line in Path("data/pubchem_100k/modalities.jsonl").open():
        m = json.loads(line)
        if m["modality"] == "name": names[m["entity_id"]] = m["value"]
    tf = featurize_texts([names[e] for e in ids], dim=512)
    images = np.load(".data_cache/v4_image64_u8.npy", mmap_mode="r")
    graphs = GraphFeaturizer().featurize_entities(ents)
    ck0 = torch.load("artifacts/v4_gine_super/v4_scaffold_pretrained_seed42_e5.pt", map_location="cpu", weights_only=False)
    structure = MolecularGraphEncoder(GraphEncoderConfig(**ck0["model_config"])); structure.load_state_dict(ck0["state_dict"])
    add_lora(structure, rank=4)
    for p in structure.parameters(): p.requires_grad_(False)
    for n, p in structure.named_parameters():
        if n.endswith(".A") or n.endswith(".B"): p.requires_grad_(True)
    ck3 = torch.load("artifacts/v4_image_alignment/finetune_seed42.pt", map_location="cpu", weights_only=False)
    image = StructureImageEncoder(output_dim=64, hidden_dim=96); image.load_state_dict(ck3["image_state"])
    ck2 = torch.load("artifacts/v4_text_alignment/name_seed42.pt", map_location="cpu", weights_only=False)
    text = TextEncoder(input_dim=512, hidden_dim=96, output_dim=64); text.load_state_dict(ck2["state_dict"])
    before = _eval_all(structure, image, text, graphs, images, tf, ents, ids, idx, val)
    print("before", before, flush=True)
    lora_params = [p for p in structure.parameters() if p.requires_grad]
    other = list(image.parameters()) + list(text.parameters())
    opt = torch.optim.AdamW([{"params": lora_params, "lr": 1e-3}, {"params": other, "lr": 1e-4}], weight_decay=1e-4)
    hist = []
    for ep in range(1, 4):
        structure.train(); image.train(); text.train(); es = time.time(); losses = []
        perm = torch.randperm(len(tr)).numpy()
        for st in range(0, len(perm), 512):
            bi = tr[perm[st:st+512]]
            zs = F.normalize(structure(collate_graphs([graphs[i] for i in bi]))["mol_embedding"], dim=-1)
            zi = F.normalize(image(_imgs(np.asarray(images[bi]))), dim=-1)
            zt = F.normalize(text(tf[bi]), dim=-1)
            loss = symmetric_infonce(zs @ zi.T, temperature=.07) + symmetric_infonce(zs @ zt.T, temperature=.07)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); losses.append(float(loss))
        hist.append({"epoch": ep, "loss": float(np.mean(losses)), "seconds": round(time.time()-es, 1)}); print(hist[-1], flush=True)
    after = _eval_all(structure, image, text, graphs, images, tf, ents, ids, idx, val)
    print("after", after, flush=True)
    out = {"name": "v4-b4-lora-v1", "before": before, "after": after, "history": hist,
           "rank": 4, "trainable_lora_params": sum(p.numel() for p in lora_params)}
    Path("reports/v4_b4_lora_val.json").write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n")
    torch.save({"structure_state": structure.state_dict(), "image_state": image.state_dict(), "text_state": text.state_dict()},
               "artifacts/v4_joint_multimodal/lora_seed42.pt")


if __name__ == "__main__":
    main()
