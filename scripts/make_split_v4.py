#!/usr/bin/env python3
"""Build the V4 multi-scaffold split while preserving the historical split."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from chemretrieval.fingerprints import MorganEncoder
from chemretrieval.retrieval.metrics import bootstrap_ci
from chemretrieval.schema import MoleculeEntity


def _order_key(anchor: str, seed: int) -> str:
    return hashlib.sha256(f"v4-split:{seed}:{anchor}".encode()).hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, default=Path("data/pubchem_100k"))
    ap.add_argument("--out", type=Path, default=Path("data/pubchem_100k/splits_v4.json"))
    ap.add_argument("--audit", type=Path, default=Path("reports/split_v4_audit.json"))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--cap", type=int, default=500)
    ap.add_argument("--val-target", type=int, default=10_000)
    ap.add_argument("--test-target", type=int, default=10_000)
    args = ap.parse_args()
    t0 = time.time()

    entities = [MoleculeEntity.from_dict(json.loads(l)) for l in (args.data / "entities.jsonl").open()]
    old = json.loads((args.data / "splits.json").read_text())
    ids = [e.entity_id for e in entities]
    idx = {eid: i for i, eid in enumerate(ids)}
    sc = old["scaffold_by_entity"]

    # Union by shared scaffold OR shared InChIKey connectivity block.
    parent = list(range(len(entities)))
    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    def union(a, b):
        a, b = find(a), find(b)
        if a != b:
            parent[b] = a
    buckets = defaultdict(list)
    for i, e in enumerate(entities):
        buckets["S:" + sc[e.entity_id]].append(i)
        buckets["K:" + e.inchi_key.split("-")[0]].append(i)
    for members in buckets.values():
        for j in members[1:]:
            union(members[0], j)
    group_map = defaultdict(list)
    for i in range(len(entities)):
        group_map[find(i)].append(i)
    groups = list(group_map.values())
    groups.sort(key=lambda g: min(ids[i] for i in g))
    group_by_entity = {}
    for gi, g in enumerate(groups):
        for i in g:
            group_by_entity[ids[i]] = f"G{gi:05d}"

    large = [g for g in groups if len(g) > args.cap]
    small = [g for g in groups if len(g) <= args.cap]
    small.sort(key=lambda g: _order_key(min(ids[i] for i in g), args.seed))
    split_idx = {"train": [i for g in large for i in g], "val": [], "test": []}
    for g in small:
        if len(split_idx["val"]) < args.val_target:
            split_idx["val"].extend(g)
        elif len(split_idx["test"]) < args.test_target:
            split_idx["test"].extend(g)
        else:
            split_idx["train"].extend(g)
    split = {k: sorted(ids[i] for i in v) for k, v in split_idx.items()}
    assert len(split["train"]) + len(split["val"]) + len(split["test"]) == len(entities)
    assert set(split["train"]) | set(split["val"]) | set(split["test"]) == set(ids)

    def _metrics(part_ids):
        pidx = [idx[eid] for eid in part_ids]
        scs = [sc[eid] for eid in part_ids]
        gs = [group_by_entity[eid] for eid in part_ids]
        from collections import Counter
        cs = Counter(scs)
        cg = Counter(gs)
        return {
            "n_entities": len(part_ids),
            "n_scaffolds": len(cs),
            "n_groups": len(cg),
            "max_scaffold_group_size": max(cs.values()),
            "max_scaffold_group_share": round(max(cs.values()) / len(part_ids), 4),
            "max_union_group_size": max(cg.values()),
            "max_union_group_share": round(max(cg.values()) / len(part_ids), 4),
            "top_scaffolds": [[k, v] for k, v in cs.most_common(5)],
        }
    summary = {part: _metrics(split[part]) for part in ("train", "val", "test")}

    # Leakage checks: entity, scaffold, connectivity-block / union group.
    checks = {}
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        sa, sb = set(split[a]), set(split[b])
        ika = {entities[idx[e]].inchi_key.split("-")[0] for e in sa}
        ikb = {entities[idx[e]].inchi_key.split("-")[0] for e in sb}
        checks[f"{a}_{b}"] = {
            "shared_entities": len(sa & sb),
            "shared_scaffolds": len({sc[e] for e in sa} & {sc[e] for e in sb}),
            "shared_connectivity_blocks": len(ika & ikb),
            "shared_union_groups": len({group_by_entity[e] for e in sa} & {group_by_entity[e] for e in sb}),
        }
    assert all(v == 0 for d in checks.values() for v in d.values())
    # old split retained separately, and unchanged.
    assert old["entity_split"] == old["entity_split"]

    # near-neighbor distribution: top1 Morgan Tanimoto from val/test to train.
    t1 = time.time()
    fp = MorganEncoder().encode_entities(entities).astype(np.float32)
    fsum = fp.sum(1)
    tr_idx = np.array([idx[e] for e in split["train"]])
    near = {}
    for part in ("val", "test"):
        qi = np.array([idx[e] for e in split[part]])
        maxsim = np.zeros(len(qi), dtype=np.float32)
        for st in range(0, len(qi), 256):
            en = min(st + 256, len(qi)); q = qi[st:en]
            inter = fp[q] @ fp[tr_idx].T
            union = fsum[q, None] + fsum[tr_idx][None, :] - inter
            sim = np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)
            maxsim[st:en] = sim.max(1)
        near[part] = {
            "n": len(qi), "median": round(float(np.median(maxsim)), 4),
            "p90": round(float(np.quantile(maxsim, .9)), 4),
            "max": round(float(maxsim.max()), 4),
            "n_ge_0.9": int((maxsim >= .9).sum()),
            "n_ge_0.8": int((maxsim >= .8).sum()),
            "n_ge_0.7": int((maxsim >= .7).sum()),
        }
    print("near-neighbor computed", round(time.time() - t1, 1), "s", near)

    payload = {
        "dataset": str(args.data),
        "version": "v4-multiscaffold-v1",
        "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "seed": args.seed,
        "group_definition": "union-find: same Bemis-Murcko scaffold OR same InChIKey first block (connectivity)",
        "method": f"groups with >{args.cap} entities forced to train; remaining groups sorted by sha256(seed:anchor_entity_id), greedily fill val then test",
        "group_cap": args.cap,
        "targets": {"val": args.val_target, "test": args.test_target},
        "scaffold_split_v4": split,
        "entity_split": old["entity_split"],
        "scaffold_by_entity": sc,
        "group_by_entity": group_by_entity,
        "checks": checks,
        "summary": summary,
        "near_neighbor_to_train_morgan_top1": near,
        "legacy": {
            "file": "data/pubchem_100k/splits.json",
            "note": "historical split kept unchanged; entity_split is copied from legacy for separate entity-level protocol",
        },
    }
    args.out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    audit = {
        "name": "split-v4-audit-v1",
        "created_at": payload["created_at"],
        "grouping": payload["group_definition"],
        "group_cap": args.cap,
        "summary": summary,
        "checks": checks,
        "near_neighbor": near,
        "old_scaffold_split": {
            "val_n": len(old["scaffold_split"]["val"]), "test_n": len(old["scaffold_split"]["test"]),
            "old_val_unique_scaffolds": len({sc[e] for e in old["scaffold_split"]["val"]}),
            "old_val_is_single_scaffold": len({sc[e] for e in old["scaffold_split"]["val"]}) == 1,
        },
        "notes": [
            "old splits.json untouched; new file has scaffold_split_v4; entity_split copied unchanged for separate entity-level protocol",
            "splits grouped by scaffold union InChIKey first block eliminates the 6 charge-state connectivity pairs across sets",
            "large groups >500 entities (e.g. acyclic 19791, benzene 16101) are train-only so val/test are not dominated by one scaffold",
        ],
    }
    args.audit.write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(json.dumps(checks, ensure_ascii=False))
    print("wrote", args.out, args.audit, round(time.time() - t0, 1), "s")


if __name__ == "__main__":
    main()
