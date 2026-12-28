#!/usr/bin/env python3
"""R1: publish a dated supplemental protocol and coverage table without training."""

from __future__ import annotations

import hashlib
import json
import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from chemretrieval.evaluation_v4 import (
    hit_at_k, rank_candidates, required_macro, set_recall_at_k, tie_any_hit, validate_query_manifest,
)

ROOT = Path(".")
EVAL = ROOT / "data/eval_v4"
MAIN = [
    "structure_to_image", "image_to_structure",
    "structure_to_name", "name_to_structure",
    "structure_to_description_deid", "description_deid_to_structure",
]
ABLATION = ["structure_to_description", "description_to_structure"]
GUARD = "structure_to_structure_scaffold"


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main() -> None:
    idx = json.loads((EVAL / "index.json").read_text())
    cand = json.loads((EVAL / "candidate_library.json").read_text())["candidate_ids"]
    rows = []
    for d in MAIN + ABLATION + [GUARD]:
        m = json.loads((EVAL / f"{d}_val.json").read_text())
        p = m["positives"]; counts = [len(v) for v in p.values()]
        rows.append({
            "direction": d, "role": "guard" if d == GUARD else ("ablation" if d in ABLATION else "primary"),
            "n_queries": len(m["query_ids"]), "n_valid": len(p),
            "coverage": round(len(p) / len(m["query_ids"]), 4),
            "positive_edges": sum(counts), "multi_positive_queries": sum(c > 1 for c in counts),
            "max_positives": max(counts) if counts else 0,
            "mean_positives": round(sum(counts) / len(counts), 4) if counts else 0,
            "query_ids_sha256": hashlib.sha256("\n".join(m["query_ids"]).encode()).hexdigest(),
            "file_sha256": sha(EVAL / f"{d}_val.json"), "candidate_sha256": m["candidate_sha256"],
        })
    by_d = {r["direction"]: r for r in rows}
    assert all(by_d[d]["n_valid"] == 10000 and by_d[d]["coverage"] == 1.0 for d in MAIN)
    assert len({by_d[d]["query_ids_sha256"] for d in MAIN}) == 1
    assert by_d[GUARD]["n_valid"] == 7791 and by_d[GUARD]["coverage"] == 0.7791
    # coverage table JSON + CSV-ish markdown
    (ROOT / "reports/v4_r1_coverage_table.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2) + "\n")
    lines = ["| direction | role | n_query | n_valid | coverage | positive_edges | multi_pos | max_pos |",
             "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for r in rows:
        lines.append(f"| {r['direction']} | {r['role']} | {r['n_queries']} | {r['n_valid']} | {r['coverage']} | {r['positive_edges']} | {r['multi_positive_queries']} | {r['max_positives']} |")
    (ROOT / "docs/v4_r1_coverage_table.md").write_text("# V4 R1 逐方向覆盖表\n\n" + "\n".join(lines) + "\n")
    # contract checks with constructed examples
    checks = {}
    ids = ["entity:B", "entity:A", "entity:C"]
    scores = [.9, .9, .1]
    order = rank_candidates(scores, ids)
    checks["tie_sort_entity_id"] = {"order": [ids[i] for i in order], "passes": order == [1, 0, 2]}
    checks["tie_any_sensitivity"] = {"deterministic_hit": hit_at_k(order, ["entity:B"], ids, 1),
                                     "tie_any": tie_any_hit(scores, ids, ["entity:B"]), "passes": hit_at_k(order, ["entity:B"], ids, 1) is False and tie_any_hit(scores, ids, ["entity:B"]) is True}
    ord1 = rank_candidates(scores, ids); perm = [2, 0, 1]
    ord2 = rank_candidates([scores[i] for i in perm], [ids[i] for i in perm])
    top2 = [ids[perm[i]] for i in ord2[:2]]
    checks["candidate_order_invariance"] = {"passes": top2 == [ids[i] for i in ord1[:2]]}
    checks["positive_omission_detected"] = {"passes": bool(validate_query_manifest({"query_ids": ["q"], "valid_query_count": 1, "positives": {"q": ["not-a-candidate"]}}, ["a", "b"]))}
    checks["duplicate_text_positive"] = {"hit1": hit_at_k([0, 1], ["a", "b"], ["a", "b"], 1),
                                         "set_recall1": set_recall_at_k([0, 1], ["a", "b"], ["a", "b"], 1),
                                         "passes": hit_at_k([0, 1], ["a", "b"], ["a", "b"], 1) and set_recall_at_k([0, 1], ["a", "b"], ["a", "b"], 1) < 1}
    try:
        required_macro({"structure_to_name": 1.0}, MAIN); missing_guard = False
    except ValueError:
        missing_guard = True
    checks["missing_direction_blocks_macro"] = {"passes": missing_guard}
    checks["all_main_query_sets_identical"] = {"passes": len({by_d[d]["query_ids_sha256"] for d in MAIN}) == 1}
    assert all(v.get("passes") for v in checks.values())
    (ROOT / "reports/v4_r1_contract_checks.json").write_text(json.dumps(checks, ensure_ascii=False, indent=2) + "\n")
    old_json = ROOT / "reports/v4_evaluation_protocol.json"; old_md = ROOT / "docs/v4_evaluation_protocol.md"
    delta = {
        "name": "v4-evaluation-protocol-supplement-20261226", "date": date.today().isoformat(),
        "status": "dated supplement, frozen before R2/R3 training; old v1 kept unchanged",
        "parent_v1": {"json": str(old_json), "json_sha256": sha(old_json), "md": str(old_md), "md_sha256": sha(old_md)},
        "supersession": "only direction set changes: six-direction primary macro uses the deidentified description directions; raw description is ablation only",
        "v1_primary_directions": json.loads(old_json.read_text())["directions"],
        "primary_directions": MAIN, "ablation_directions": ABLATION,
        "query_policy": {"n_queries": 10000, "same_query_ids_all_six": True,
                         "query_ids_sha256": by_d[MAIN[0]]["query_ids_sha256"],
                         "candidate_library": "data/eval_v4/candidate_library.json", "n_candidates": len(cand)},
        "guard_policy": {"direction": GUARD, "n_valid": 7791, "self_excluded": True,
                         "query_ids": "use list(positives.keys()) not all 10000 query_ids"},
        "positive_policy": {
            "structure_to_image": "same entity via unique image content hash", "image_to_structure": "same image hash group",
            "structure_to_name": "all entities sharing exact name", "name_to_structure": "all entities sharing exact name",
            "structure_to_description_deid": "all entities sharing the exact de-identified description group",
            "description_deid_to_structure": "same de-identified description group", "scaffold": "same scaffold excluding self"},
        "tie_policy": {"primary": "descending score; ties broken ascending entity_id (rank_candidates)",
                       "sensitivity_only": "tie_any: any candidate tied at max score is positive; not used for primary macro"},
        "metric_definitions": {
            "hit@1": "boolean: any top-1 candidate is in positives (multi-positive safe)",
            "set_recall@1": "|top1 candidate ∩ positives| / |positives|; report separately, NOT equal to Hit@1",
            "hit@5/hit@10": "any positive in top-k", "set_recall@5/10": "same set recall formula at k",
            "macro": "only average all six primary directions; missing any direction => ValueError / no macro"},
        "invalid_if_missing_any_direction": True,
        "contract_checks": "reports/v4_r1_contract_checks.json",
        "coverage_table": "reports/v4_r1_coverage_table.json",
    }
    (ROOT / "reports/v4_r1_protocol_delta.json").write_text(json.dumps(delta, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"main": MAIN, "checks": {k: v.get("passes") for k, v in checks.items()}}, ensure_ascii=False))
    print("wrote protocol delta + coverage + checks")


if __name__ == "__main__":
    main()
