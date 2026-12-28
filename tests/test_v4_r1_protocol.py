import hashlib
import json
from pathlib import Path

import numpy as np

from chemretrieval.evaluation_v4 import hit_at_k, rank_candidates, set_recall_at_k, tie_any_hit


def test_v4_r1_supplement_and_coverage_contract():
    delta = json.loads(Path("reports/v4_r1_protocol_delta.json").read_text())
    assert "structure_to_description_deid" in delta["primary_directions"]
    assert "structure_to_description" not in delta["primary_directions"]
    assert len(delta["primary_directions"]) == 6
    assert delta["supersession"].startswith("only direction set changes")
    assert hashlib.sha256(Path("reports/v4_evaluation_protocol.json").read_bytes()).hexdigest() == delta["parent_v1"]["json_sha256"]
    cov = {r["direction"]: r for r in json.loads(Path("reports/v4_r1_coverage_table.json").read_text())}
    for d in delta["primary_directions"]:
        assert cov[d]["n_valid"] == 10000 and cov[d]["coverage"] == 1.0
    assert cov["structure_to_structure_scaffold"]["n_valid"] == 7791
    checks = json.loads(Path("reports/v4_r1_contract_checks.json").read_text())
    assert all(v["passes"] for v in checks.values())


def test_v4_r1_metric_definitions_constructed_cases():
    ids = ["entity:B", "entity:A", "entity:C"]
    scores = [.9, .9, .1]
    order = rank_candidates(scores, ids)
    assert [ids[i] for i in order] == ["entity:A", "entity:B", "entity:C"]
    assert hit_at_k(order, ["entity:B"], ids, 1) is False
    assert tie_any_hit(scores, ids, ["entity:B"]) is True
    assert set_recall_at_k([0, 1], ["a", "b"], ["a", "b"], 1) == 0.5
    r1 = rank_candidates(scores, ids)
    r2 = rank_candidates([scores[i] for i in [2, 0, 1]], [ids[i] for i in [2, 0, 1]])
    assert [ids[i] for i in r1[:2]] == ["entity:A", "entity:B"]
    assert [ids[[2, 0, 1][i]] for i in r2[:2]] == ["entity:A", "entity:B"]


def test_v4_r2_budget_and_smoke_contract():
    b = json.loads(Path("reports/v4_r2_budget.json").read_text())
    assert b["parameter_counts"]["independent_total"] == 274806
    assert b["parameter_counts"]["shared_total"] == 189778
    assert b["parameter_counts"]["difference"] == 85028
    assert b["matching"]["matched"] is False
    s = json.loads(Path("reports/v4_r2_smoke_seed42.json").read_text())
    assert s["stage"] == "smoke_only_unmatched_budget_exploratory"
    assert s["n_train"] == 2048 and s["steps"] == 4
    assert s["shared_guard_hit1"] == 0.8749


def test_v4_r2_full_exploratory_contract():
    r = json.loads(Path("reports/v4_r2_paired_val.json").read_text())
    assert r["budget_matched"] is False
    assert r["stage"] == "full_v4train_seed42_unmatched_budget_exploratory"
    z = np.load("artifacts/v4_r2/paired_val_per_query.npz")
    assert len(z.files) == 16
    for d, v in r["shared"].items():
        assert abs(float(z["hit1_" + d + "_shared"].mean()) - v) < 1e-9
    assert abs(float(z["hit1_guard_shared"].mean()) - r["shared_guard_hit1"]) < 1e-4


def test_v4_r3_readout_negative_and_resolution_contract():
    r = json.loads(Path("reports/v4_r3_readout_ablation.json").read_text())
    assert r["status"] == "complete_readout_negative_stop_route"
    assert r["results"]["atom_mean"]["name"]["structure_to_name"] < r["results"]["mol_embedding"]["name"]["structure_to_name"]
    assert r["guard_hit1"]["atom_mean"] < r["guard_hit1"]["mol_embedding"]
    v = r["image_paired_check"]["variants"]
    assert v["original_160"]["hit@1"] == .115 and v["rdkit_default_128"]["hit@1"] == 0.0
    assert v["rdkit_default_128"]["mean_cos_to_original_embedding"] == .3857
    assert r["image_multi_resolution"]["multi_resolution_aug"]["rerender128"]["hit@1"] > 0


def test_v4_r4_r5_decision_contract():
    r4 = json.loads(Path("reports/v4_r4_decision.json").read_text())
    led = json.loads(Path("reports/v4_r4_candidate_ledger.json").read_text())
    assert led["any_eligible_six_direction_guard_pass"] is False
    assert all(x["status"] != "eligible_but_not_fully_scored" for x in led["candidates"])
    assert r4["seed42_screen_passed"] is False
    assert r4["seeds_run"] == [42] and r4["seeds_skipped"] == [43, 44]
    assert r4["checks"]["budget_matched"]["verdict"] == "evidence_insufficient"
    assert r4["checks"]["seed42_scaffold_guard"]["passed"] is False
    r5 = json.loads(Path("reports/v4_r5_failure_decision.json").read_text())
    assert r5["c4_started"] is False and r5["single_checkpoint_created"] is False
    assert r5["large_scale_five_task_training"] is False
