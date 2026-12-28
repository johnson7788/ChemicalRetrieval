#!/usr/bin/env python3
"""Error analysis for the frozen supervised GINE on 100k test splits."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def group_rows(mask, y_m, y_g):
    return {
        "n": int(mask.sum()),
        "morgan_hit@1": round(float(y_m[mask].mean()), 4) if mask.any() else None,
        "gine_sup_hit@1": round(float(y_g[mask].mean()), 4) if mask.any() else None,
        "delta": round(float((y_g[mask].astype(float) - y_m[mask].astype(float)).mean()), 4) if mask.any() else None,
    }


def main() -> None:
    ents = [json.loads(l) for l in Path("data/pubchem_100k/entities.jsonl").open()]
    ids = [e["entity_id"] for e in ents]
    idx = {e: i for i, e in enumerate(ids)}
    splits = json.loads(Path("data/pubchem_100k/splits.json").read_text())
    sc = splits["scaffold_by_entity"]
    code = {s: i for i, s in enumerate(sorted(set(sc.values())))}
    labels = np.array([code[sc[i]] for i in ids])
    counts = np.bincount(labels)
    r = json.loads(Path("reports/scale_gine_super_test.json").read_text())
    out = {"name": "scale-gine-supervised-error-analysis-v1", "protocols": {}}
    for scope, sk in (("entity_level", "entity_split"), ("scaffold_level", "scaffold_split")):
        p = r["protocols"][scope]
        qidx = np.array([idx[e] for e in splits[sk]["test"]])
        ok = counts[labels[qidx]] - 1 > 0
        qi = qidx[ok]
        y_m = np.array(p["per_seed"][0]["raw_morgan_hit1"], dtype=bool)
        gy = [np.array(s["raw_hit1"], dtype=bool) for s in p["per_seed"]]
        y_g = np.mean(gy, 0) >= 0.5
        size = counts[labels[qi]]
        mw = np.array([ents[i]["molecular_weight"] or 0 for i in qi])
        smi = [ents[i]["canonical_smiles"] for i in qi]
        stereo = np.array([("@" in s or "/" in s or "\\" in s) for s in smi])
        out["protocols"][scope] = {
            "eligible": len(qi),
            "win_loss": {
                "both_hit": int((y_m & y_g).sum()),
                "both_miss": int((~y_m & ~y_g).sum()),
                "gine_only": int((~y_m & y_g).sum()),
                "morgan_only": int((y_m & ~y_g).sum()),
            },
            "groups": {
                "scaffold_size": {
                    f"{lo}-{hi if hi < 99999 else 'inf'}": group_rows((size >= lo) & (size <= hi), y_m, y_g)
                    for lo, hi in [(2, 5), (6, 20), (21, 100), (101, 1000), (1001, 99999)]
                },
                "mw": {
                    f"{lo}-{hi}": group_rows((mw >= lo) & (mw < hi), y_m, y_g)
                    for lo, hi in [(0, 200), (200, 300), (300, 400), (400, 500), (500, 99999)]
                },
                "stereo_flag": {
                    "no_stereo_marker": group_rows(~stereo, y_m, y_g),
                    "stereo_marker": group_rows(stereo, y_m, y_g),
                },
                "acyclic_scaffold": {
                    "acyclic": group_rows(np.array([sc[e] == "__ACYCLIC__" for e in [ids[i] for i in qi]]), y_m, y_g),
                    "non_acyclic": group_rows(np.array([sc[e] != "__ACYCLIC__" for e in [ids[i] for i in qi]]), y_m, y_g),
                },
            },
            "failure_examples_morgan_hit_gine_miss": [
                {"entity_id": ids[qi[i]], "name": ents[qi[i]]["name"][:180],
                 "smiles": ents[qi[i]]["canonical_smiles"][:180],
                 "scaffold": sc[ids[qi[i]]][:120], "scaffold_size": int(size[i]),
                 "gine_seed_hits": [bool(g[i]) for g in gy]}
                for i in np.flatnonzero(y_m & ~y_g)[:8]
            ],
            "gain_examples_morgan_miss_gine_hit": [
                {"entity_id": ids[qi[i]], "name": ents[qi[i]]["name"][:180],
                 "smiles": ents[qi[i]]["canonical_smiles"][:180],
                 "scaffold": sc[ids[qi[i]]][:120], "scaffold_size": int(size[i])}
                for i in np.flatnonzero(~y_m & y_g)[:5]
            ],
        }
    Path("reports/scale_gine_error_analysis.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2) + "\n"
    )
    for scope, p in out["protocols"].items():
        print("\n", scope, p["win_loss"])
        for g in ("scaffold_size", "mw", "stereo_flag", "acyclic_scaffold"):
            print(g)
            for k, v in p["groups"][g].items():
                print(" ", k, v)
        print("failure examples", p["failure_examples_morgan_hit_gine_miss"][:3])


if __name__ == "__main__":
    main()
