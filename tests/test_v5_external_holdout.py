import json
from pathlib import Path


def test_v5_external_holdout_disjoint_and_contract():
    r = json.loads(Path("reports/v5_external_holdout.json").read_text())
    assert r["n_entities"] == 1752
    assert r["scaffold_disjoint_v4"] is True
    assert r["same_scaffold_guard"]["valid_queries"] == 141
    assert r["same_scaffold_guard"]["gine_sup_seed42_hit1"] == 0.0
    assert len(r["query_ids"]) == 1752 == len(set(r["query_ids"]))
    assert r["query_ids_sha256"] == __import__("hashlib").sha256("\n".join(r["query_ids"]).encode()).hexdigest()


def test_v5_r1_distill_screen_failed_contract():
    r = json.loads(Path("reports/v5_r1_distill_seed42.json").read_text())
    assert r["any_screen_pass"] is False
    assert r["candidates"][0]["guard_hit1"] == .7443
    assert r["candidates"][1]["guard_hit1"] == .766
    assert r["candidates"][0]["macro_diff_vs_control"] < 0
    assert "V5-2 NOT started" in r["next"]
