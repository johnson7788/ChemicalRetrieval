#!/usr/bin/env python3
"""R4 decision: seed42 screen, no seed43/44 if screen fails; optional descriptive bootstrap."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import numpy as np

MAIN = ["structure_to_image", "image_to_structure", "structure_to_name", "name_to_structure",
        "structure_to_description_deid", "description_deid_to_structure"]


def main():
    rep = json.loads(Path("reports/v4_r2_paired_val.json").read_text())
    base = json.loads(Path("reports/v4_gine_super_val_seed42.json").read_text())["val"]
    z = np.load("artifacts/v4_r2/paired_val_per_query.npz")
    diff = np.mean(np.stack([z["hit1_" + d + "_shared"] - z["hit1_" + d + "_independent"] for d in MAIN], 1), 1)
    qids = json.loads(Path("data/eval_v4/structure_to_image_val.json").read_text())["query_ids"]
    sc = json.loads(Path("data/pubchem_100k/splits_v4.json").read_text())["scaffold_by_entity"]
    groups = {}
    for i, q in enumerate(qids): groups.setdefault(sc[q], []).append(i)
    garr = [np.array(v) for v in groups.values()]
    rng = np.random.default_rng(20261224)
    qbs = np.array([diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(1000)])
    cbs = np.array([diff[np.concatenate([garr[i] for i in rng.integers(0, len(garr), len(garr))])].mean() for _ in range(1000)])
    guard_threshold = round(base["hit@1"] - .01, 6)
    drop_guard = round(rep["shared_guard_hit1"] - base["hit@1"], 6)
    direction_diff = {d: round(rep["shared"][d] - rep["independent"][d], 6) for d in MAIN}
    max_drop = round(-min(min(v, 0) for v in direction_diff.values()), 6)
    checks = {
        "budget_matched": {"passed": bool(rep["budget_matched"]), "verdict": "evidence_insufficient",
                           "reason": "R2 comparison is unmatched exploratory; cannot stand as the equal-budget control"},
        "seed42_scaffold_guard": {"candidate": rep["shared_guard_hit1"], "reference": base["hit@1"],
                                   "absolute_drop": drop_guard, "allowed_drop": .01, "threshold": guard_threshold,
                                   "passed": drop_guard >= -.01, "verdict": "fail"},
        "seed42_macro_positive": {"candidate_macro": rep["shared_macro_hit1"], "reference_unmatched_macro": rep["independent_macro_hit1"],
                                   "diff": round(rep["shared_macro_hit1"] - rep["independent_macro_hit1"], 6),
                                   "passed": rep["shared_macro_hit1"] > rep["independent_macro_hit1"],
                                   "verdict": "fail"},
        "seed42_no_direction_drop_over_.02": {"direction_diffs": direction_diff, "max_drop": max_drop,
                                               "allowed": .02, "passed": max_drop <= .02, "verdict": "pass (descriptive only)"},
    }
    out = {
        "name": "v4-r4-decision-v1", "date": date.today().isoformat(),
        "protocol": "v4-evaluation-protocol-supplement-20261226",
        "candidate": "r2_shared_full_seed42_exploratory",
        "candidate_ledger": "reports/v4_r4_candidate_ledger.json",
        "candidate_budget_matched": bool(rep["budget_matched"]),
        "seed42_baseline_gine_supcon_hit1": base["hit@1"],
        "seed42_guard": rep["shared_guard_hit1"], "seed42_macro": rep["shared_macro_hit1"],
        "seed42_independent_macro": rep["independent_macro_hit1"],
        "checks": checks,
        "seed42_screen_passed": False,
        "screen_verdict": "fail_seed42_and_evidence_insufficient_budget",
        "seeds_run": [42], "seeds_skipped": [43, 44],
        "skip_reason": "seed42 screen failed -> per R4 rule do not run 43/44",
        "seed_metrics": {"42": {"macro": rep["shared_macro_hit1"], "guard": rep["shared_guard_hit1"]},
                         "43": None, "44": None},
        "seed_mean_sd": {"mean": None, "sd": None, "note": "not available: only seed42; seeds43/44 skipped by rule"},
        "formal_bootstrap": {"status": "not run", "reason": "requires 3 seeds and eligible candidate"},
        "exploratory_seed42_bootstrap": {
            "point_diff": round(float(diff.mean()), 6), "n_resamples": 1000, "seed": 20261224,
            "query_bootstrap_95ci": [round(float(x), 6) for x in np.percentile(qbs, [2.5, 97.5])],
            "scaffold_cluster_bootstrap_95ci": [round(float(x), 6) for x in np.percentile(cbs, [2.5, 97.5])],
            "method": "paired per-query mean over six Hit@1 (same entity synchronized); query resample or scaffold cluster resample",
            "label": "descriptive only; not formal R4 evidence (single seed, unmatched budget)"},
        "final_status": "no_candidate_passed_seed42_screen",
        "decision": "R4 fails at seed42: candidate guard .8138 < .867679 and macro diff negative; budget unmatched too. Do not seed43/44. R5 follows failure branch.",
    }
    Path("reports/v4_r4_decision.json").write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
