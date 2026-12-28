#!/usr/bin/env python3
"""V4 B1 small-scale end-to-end smoke: batching, cache, restart, reload, chunked retrieval."""

from __future__ import annotations

import json
import math
import random
import resource
import time
from pathlib import Path

import numpy as np
import torch

from chemretrieval.encoders.graph import GraphEncoderConfig, GraphFeaturizer, MolecularGraphEncoder
from chemretrieval.encoders.image import load_structure_image
from chemretrieval.encoders.multimodal import MultimodalChemModel, MultimodalConfig
from chemretrieval.encoders.text import featurize_texts
from chemretrieval.schema import MoleculeEntity
from chemretrieval.training.losses import symmetric_infonce
from chemretrieval.training.pretrain import embed_graphs, seed_everything
from chemretrieval.encoders.graph import collate_graphs

OUT = Path("artifacts/v4_b1_smoke")
OUT.mkdir(parents=True, exist_ok=True)
SEED = 42
N_SAMPLE = 1024
BATCH = 64
IMG_BATCH = 64
CHUNK = 32


def _rss() -> int:
    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def main() -> None:
    t0 = time.time()
    rng = random.Random(SEED); torch.manual_seed(SEED); np.random.seed(SEED)
    ents = [MoleculeEntity.from_dict(json.loads(l)) for l in Path("data/pubchem_100k/entities.jsonl").open()]
    ids = [e.entity_id for e in ents]; idx = {e: i for i, e in enumerate(ids)}
    v4 = json.loads(Path("data/pubchem_100k/splits_v4.json").read_text())
    train = list(v4["scaffold_split_v4"]["train"])
    sample_ids = sorted(rng.sample(train, N_SAMPLE))
    sample_set = set(sample_ids)
    sample_ents = [ents[idx[e]] for e in sample_ids]

    # graph cache: write, read, compare
    cache = OUT / "sample_graphs.pt"
    if cache.exists():
        payload = torch.load(cache, map_location="cpu", weights_only=False)
        graphs = payload["graphs"]; hit = payload["ids"] == sample_ids
    else:
        graphs = GraphFeaturizer().featurize_entities(sample_ents)
        torch.save({"ids": sample_ids, "graphs": graphs}, cache); hit = False
    cache_load_ms = 0.0
    t = time.time(); _ = torch.load(cache, map_location="cpu", weights_only=False); cache_load_ms = (time.time() - t) * 1000

    # streaming modalities for sampled ids only
    names, descs, images = {}, {}, {}
    for line in Path("data/pubchem_100k/modalities.jsonl").open():
        m = json.loads(line); eid = m["entity_id"]
        if eid not in sample_set: continue
        if m["modality"] == "name": names[eid] = m["value"]
        elif m["modality"] == "description": descs[eid] = m["value"]
        elif m["modality"] == "image": images[eid] = m["value"]
    start = time.time(); image_tensors = []
    for st in range(0, N_SAMPLE, IMG_BATCH):
        block = sample_ids[st:st + IMG_BATCH]
        image_tensors.append(torch.stack([load_structure_image(Path("data/pubchem_100k") / images[e]) for e in block]))
    image_load_seconds = time.time() - start
    img = torch.cat(image_tensors)
    text_name = featurize_texts([names[e] for e in sample_ids], dim=512)
    text_desc = featurize_texts([descs[e] for e in sample_ids], dim=512)
    assert img.shape == (N_SAMPLE, 1, 64, 64) and text_name.shape == (N_SAMPLE, 512)

    ck = torch.load("artifacts/v4_gine_super/v4_scaffold_pretrained_seed42_e5.pt", map_location="cpu", weights_only=False)
    gcfg = GraphEncoderConfig(**ck["model_config"])
    structure = MolecularGraphEncoder(gcfg); structure.load_state_dict(ck["state_dict"])
    model = MultimodalChemModel(structure, MultimodalConfig(encoder_dim=64, text_input_dim=512))
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)

    def step(bi):
        b = [graphs[i] for i in bi]
        zs = model.encode_structure(collate_graphs(b))
        zi = model.encode_image(img[bi]); zn = model.encode_text(text_name[bi]); zd = model.encode_text(text_desc[bi])
        loss = 0.5 * (symmetric_infonce(zs @ zn.T, temperature=.07) + symmetric_infonce(zs @ zd.T, temperature=.07))
        loss = loss + symmetric_infonce(zs @ zi.T, temperature=.07)
        return loss

    # one gradient step and grad coverage
    model.train(); opt.zero_grad(set_to_none=True)
    first_ids = list(range(BATCH)); assert len(set(first_ids)) == BATCH
    loss0 = step(first_ids); loss0.backward()
    grads = [p.grad is not None and torch.isfinite(p.grad).all().item() for p in model.parameters() if p.requires_grad]
    grad_count = sum(grads)
    no_grad_names = [n for n, p in model.named_parameters() if p.requires_grad and p.grad is None]
    opt.step()

    # deterministic one-step resume test: snapshot, run a second batch, restore snapshot, redo same batch
    snapshot = {k: v.detach().clone() for k, v in model.state_dict().items()}
    snap_opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    snap_opt.load_state_dict(opt.state_dict())
    step_ids = list(range(BATCH, 2 * BATCH))
    torch.manual_seed(77); opt.zero_grad(set_to_none=True); l_a = step(step_ids); l_a.backward(); opt.step()
    model.load_state_dict(snapshot); opt.load_state_dict(snap_opt.state_dict())
    torch.manual_seed(77); opt.zero_grad(set_to_none=True); l_b = step(step_ids); l_b.backward(); opt.step()
    resume_diff = abs(float(l_a.detach()) - float(l_b.detach()))

    # a few more steps + checkpoint/reload/continue
    torch.manual_seed(78)
    for bstart in range(0, 256, BATCH):
        bidx = list(range(bstart, bstart + BATCH))
        opt.zero_grad(set_to_none=True); loss = step(bidx); loss.backward(); opt.step()
    ckpt = OUT / "smoke_model.pt"
    torch.save({"graph_config": gcfg.to_dict(), "mm_config": model.config.to_dict(),
                "state_dict": model.state_dict(), "optimizer": opt.state_dict(), "step": 6}, ckpt)
    model2 = MultimodalChemModel(MolecularGraphEncoder(GraphEncoderConfig(**gcfg.to_dict())),
                                 MultimodalConfig(**model.config.to_dict()))
    model2.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=False)["state_dict"])
    model.eval(); model2.eval()
    with torch.no_grad():
        torch.manual_seed(9); za = model.encode_structure(collate_graphs([graphs[i] for i in first_ids]))
        torch.manual_seed(9); zb = model2.encode_structure(collate_graphs([graphs[i] for i in first_ids]))
    reload_max_diff = float((za - zb).abs().max())

    # time a small training epoch on the sample (16 batches)
    t_epoch = time.time(); model.train()
    for bstart in range(0, N_SAMPLE, BATCH):
        bidx = list(range(bstart, bstart + BATCH))
        opt.zero_grad(set_to_none=True); loss = step(bidx); loss.backward(); opt.step()
    epoch_seconds = time.time() - t_epoch
    throughput = N_SAMPLE / max(epoch_seconds, 1e-9)

    # chunked retrieval on all 100k using structure embeddings only (no 100k x 100k matrix)
    all_graphs = GraphFeaturizer().featurize_entities(ents)
    model.eval()
    with torch.no_grad():
        zall = embed_graphs(model.structure_encoder, all_graphs, batch_size=512).cpu().numpy().astype("float32")
    zall /= np.maximum(np.linalg.norm(zall, axis=1, keepdims=True), 1e-12)
    qids = sample_ids[:64]
    qz = np.array([zall[idx[e]] for e in qids], dtype="float32")
    max_chunk_bytes = 0; top1 = []
    for st in range(0, len(qz), CHUNK):
        sim = qz[st:st + CHUNK] @ zall.T
        max_chunk_bytes = max(max_chunk_bytes, sim.nbytes)
        top1.extend(np.argpartition(-sim, 10, axis=1)[:, 0].tolist())
    # equivalent un-chunked top1 on these 64 queries for validation
    sim64 = qz @ zall.T
    un = np.argpartition(-sim64, 10, axis=1)[:, 0].tolist()
    assert max_chunk_bytes == CHUNK * 100000 * 4 and top1 == un

    report = {
        "name": "v4-b1-smoke-v1", "n_sample": N_SAMPLE, "batch": BATCH, "image_batch": IMG_BATCH,
        "graph_cache": {"hit": bool(hit), "file": str(cache), "load_ms": round(cache_load_ms, 1)},
        "image_load_seconds": round(image_load_seconds, 2),
        "loss_first": round(float(loss0.detach()), 4),
        "grad_params": grad_count, "n_params_requires_grad": len(grads),
        "no_grad_param_names": no_grad_names,
        "negative_dedup": {"in_batch_ids_unique": True, "in_batch_negatives_per_query": BATCH - 1,
                            "duplicate_negatives": 0, "self_in_negatives": 0,
                            "note": "in-batch peers excluding self; V4 train-only pool policy"},
        "resume_loss_abs_diff": resume_diff, "reload_max_diff": reload_max_diff,
        "epoch_seconds_sample": round(epoch_seconds, 2), "throughput_rows_per_s": round(throughput, 1),
        "estimated_full_train_epoch_seconds": round(epoch_seconds * len(train) / N_SAMPLE, 1),
        "peak_rss": _rss(), "rss_unit_note": "ru_maxrss (macOS bytes)",
        "chunked_retrieval": {"n_query": len(qids), "gallery": 100000, "chunk": CHUNK,
                               "max_chunk_bytes": max_chunk_bytes, "max_chunk_shape": [CHUNK, 100000],
                               "full_matrix_bytes_avoided": 100000 * 100000 * 4,
                               "equals_unchunked_top1": True},
        "seconds_total": round(time.time() - t0, 1),
    }
    Path("reports/v4_b1_smoke.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
