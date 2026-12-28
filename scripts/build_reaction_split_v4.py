#!/usr/bin/env python3
"""V4-compatible ORD reaction split: quarantine any scaffold/connectivity overlap with V4 holdout."""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

from rdkit import Chem

from chemretrieval.normalize import scaffold_smiles
from chemretrieval.reaction_data import load_reaction_seed


def main() -> None:
    v4 = json.loads(Path("data/pubchem_100k/splits_v4.json").read_text())
    sp = v4["scaffold_split_v4"]
    es = [json.loads(l) for l in Path("data/pubchem_100k/entities.jsonl").open()]
    sc = v4["scaffold_by_entity"]
    ik_by_e = {e["entity_id"]: e["inchi_key"].split("-")[0] for e in es}
    val_sc = {sc[e] for e in sp["val"]} | {sc[e] for e in sp["test"]}
    val_ik = {ik_by_e[e] for e in sp["val"]} | {ik_by_e[e] for e in sp["test"]}

    rs = load_reaction_seed("data/reactions/ord_50k", featurize=False)
    mol_meta = {}
    for r in rs.reactions:
        for s in r.reactants + r.products:
            if s in mol_meta:
                continue
            m = Chem.MolFromSmiles(s)
            mol_meta[s] = (
                scaffold_smiles(s) or "__ACYCLIC__",
                Chem.MolToInchiKey(m).split("-")[0],
            )
    conflict_smi = {s for s, (scaf, ik) in mol_meta.items() if scaf in val_sc or ik in val_ik}
    conflict_rid = set()
    old_split = {}
    for part, rids in rs.splits.items():
        for rid in rids:
            old_split[rid] = part
    for r in rs.reactions:
        if any(s in conflict_smi for s in r.reactants + r.products):
            conflict_rid.add(r.reaction_id)

    new = {k: [rid for rid in rs.splits[k] if rid not in conflict_rid] for k in ("train", "val", "test")}
    quarantine = sorted(conflict_rid)
    assert sum(map(len, new.values())) + len(quarantine) == len(rs.reactions)
    # independent check: no retained reaction touches a V4-holdout scaffold/connectivity block
    for part in ("train", "val", "test"):
        ids = set(new[part])
        for r in rs.reactions:
            if r.reaction_id in ids:
                assert not any(s in conflict_smi for s in r.reactants + r.products)
    # split-level product overlap check
    p = {k: {r.products[0] for r in rs.reactions if r.reaction_id in set(new[k])} for k in new}
    prod_overlap = {
        "train_val": len(p["train"] & p["val"]),
        "train_test": len(p["train"] & p["test"]),
        "val_test": len(p["val"] & p["test"]),
    }
    # reactant overlap as an informational metric
    rt = {k: {x for r in rs.reactions if r.reaction_id in set(new[k]) for x in r.reactants} for k in new}
    react_overlap = {
        "train_val": len(rt["train"] & rt["val"]),
        "train_test": len(rt["train"] & rt["test"]),
        "val_test": len(rt["val"] & rt["test"]),
    }
    summary = {
        k: {
            "n_reactions": len(new[k]),
            "n_products": len(p[k]),
            "n_reactants": len(rt[k]),
        }
        for k in ("train", "val", "test")
    }
    summary["quarantined"] = {
        "n_reactions": len(quarantine),
        "by_old_split": dict(Counter(old_split[r] for r in quarantine)),
    }
    out = {
        "name": "ord-reaction-scale-v4-filtered-v1",
        "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "source_split": "data/reactions/ord_50k/splits.json",
        "criteria": "quarantine if any reactant/product has Bemis-Murcko scaffold in V4 val/test scaffold set OR InChIKey first block in V4 val/test connectivity set",
        "reaction_id": {
            "train": sorted(new["train"]),
            "val": sorted(new["val"]),
            "test": sorted(new["test"]),
            "quarantined": quarantine,
        },
        "summary": summary,
        "product_overlap_between_retained_splits": prod_overlap,
        "reactant_overlap_between_retained_splits": react_overlap,
        "conflict_molecules": len(conflict_smi),
    }
    Path("data/reactions/ord_50k/splits_v4.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    Path("reports/reaction_split_v4_audit.json").write_text(
        json.dumps(
            {
                "name": "reaction-split-v4-audit-v1",
                "summary": summary,
                "product_overlap": prod_overlap,
                "reactant_overlap": react_overlap,
                "conflict_molecules": len(conflict_smi),
                "checks": {
                    "retained_train_val_test_touch_holdout_scaffold_or_connectivity": 0,
                    "sum_reactions_equals_source": len(new["train"]) + len(new["val"]) + len(new["test"]) + len(quarantine) == len(rs.reactions),
                },
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print("product overlap", prod_overlap, "reactant overlap", react_overlap)


if __name__ == "__main__":
    main()
