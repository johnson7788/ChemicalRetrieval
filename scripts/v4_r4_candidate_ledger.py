#!/usr/bin/env python3
"""R4 candidate ledger: seed42 screen across all reported B4 candidates."""

from __future__ import annotations

import json
from pathlib import Path

THRESHOLD = .867679
RECORDS = [
    ("joint", "v4_joint_multimodal_val_joint.json", .6801, 4, "measured"),
    ("joint_scaffold", "v4_joint_multimodal_val_joint_scaffold.json", .7421, 4, "measured"),
    ("joint_scaffold_w15", "v4_joint_multimodal_val_joint_scaffold_w15.json", .7799, 4, "measured"),
    ("joint_anchor5", "v4_joint_multimodal_val_joint_anchor5.json", .7542, 4, "measured"),
    ("b4_lora", "v4_b4_lora_val.json", .7614, 4, "measured"),
    ("b4_pcgrad", "v4_b4_pcgrad_val.json", .77, 4, "measured"),
    ("b4_dual_head_adapter", "v4_b4_dual_head_adapter.json", .8777, 4, "reported_constant_by_construction"),
    ("b4_per_modality_adapter", "v4_b4_per_modality_adapter.json", .8777, 4, "reported_constant_by_construction"),
    ("b4_recovery_head", "v4_b4_recovery_head.json", .7246, 2, "measured"),
    ("b4_scaffold_head", "v4_b4_scaffold_head.json", .7727, 0, "measured"),
    ("b4_adapter_experiment", "v4_b4_adapter_experiment.json", .8777, 4, "reported_constant_by_construction_old_directions"),
    ("b4_adapter_mlp", "v4_b4_adapter_mlp.json", .8777, 0, "reported_constant_by_construction"),
]


def main():
    rows = []
    for name, fn, guard, n, ev in RECORDS:
        passed = guard >= THRESHOLD
        rows.append({"id": name, "report": "reports/" + fn, "guard_hit1": guard,
                     "guard_threshold": THRESHOLD, "guard_pass": passed, "guard_evidence": ev,
                     "n_main_directions": n, "six_main_directions": n >= 6,
                     "status": "fail_guard" if not passed else ("evidence_insufficient_missing_main_directions" if n < 6 else "eligible_but_not_fully_scored")})
    r2 = json.loads(Path("reports/v4_r2_paired_val.json").read_text())
    rows.append({"id": "r2_shared_full_seed42", "report": "reports/v4_r2_paired_val.json",
                 "guard_hit1": r2["shared_guard_hit1"], "guard_threshold": THRESHOLD,
                 "guard_pass": r2["shared_guard_hit1"] >= THRESHOLD, "guard_evidence": "measured",
                 "n_main_directions": 6, "six_main_directions": True,
                 "status": "fail_guard_and_budget_unmatched", "budget_matched": False})
    out = {"name": "v4-r4-candidate-ledger-v1", "threshold": THRESHOLD, "candidates": rows,
           "n_candidates": len(rows),
           "any_eligible_six_direction_guard_pass": any(r["guard_pass"] and r["six_main_directions"] for r in rows),
           "note": "no candidate passes seed42 screen; guard-passing but incomplete models are evidence insufficient; by-construction guard constants are not measured evidence"}
    Path("reports/v4_r4_candidate_ledger.json").write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
