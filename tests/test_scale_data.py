import json
from pathlib import Path

from chemretrieval.retrieval.metrics import bootstrap_ci


def test_100k_expansion_counts_and_coverage():
    root = Path("data/pubchem_100k")
    manifest = json.loads((root / "manifest.json").read_text())
    assert manifest["entity_count"] == 100_000
    assert manifest["modality_record_count"] == 400_000
    cov = json.loads((root / "coverage.json").read_text())["modality_coverage"]
    for modality in ("structure", "name", "image", "description"):
        assert cov[modality]["fraction"] == 1.0
    assert sum(1 for _ in (root / "images").glob("*.png")) == 100_000
    assert (root / "knowledge.json").stat().st_size > 10_000_000
    assert (root / "evaluation_protocol.json").exists()


def test_100k_scaffold_test_has_5000_entities_500_scaffolds():
    sp = json.loads(Path("data/pubchem_100k/splits.json").read_text())
    assert len(sp["entity_split"]["test"]) == 10_000
    assert len(sp["scaffold_split"]["test"]) >= 5_000
    sc = sp["scaffold_by_entity"]
    test_scaffolds = {sc[e] for e in sp["scaffold_split"]["test"]}
    train_scaffolds = {sc[e] for e in sp["scaffold_split"]["train"]}
    assert len(test_scaffolds) >= 500
    assert not (test_scaffolds & train_scaffolds)


def test_ord_50k_manifest_and_splits():
    root = Path("data/reactions/ord_50k")
    manifest = json.loads((root / "manifest.json").read_text())
    assert manifest["n_reactions"] == 70_916
    assert manifest["n_reactions"] >= 50_000
    assert manifest["split_reaction_counts"] == {
        "train": 60_167, "val": 6_285, "test": 4_464,
    }
    assert len(json.loads((root / "source_files.json").read_text())) == 48


def test_bootstrap_ci_is_deterministic():
    a = bootstrap_ci([0.0, 1.0, 1.0, 0.0, 1.0], n_resamples=200, seed=7)
    b = bootstrap_ci([0.0, 1.0, 1.0, 0.0, 1.0], n_resamples=200, seed=7)
    assert a == b
    assert a["ci_low"] <= a["mean"] <= a["ci_high"]


def test_100k_fingerprint_baseline_report_has_ci():
    r = json.loads(Path("reports/scale_fingerprint_baseline.json").read_text())
    assert r["results"]["entity_level"]["eligible_query_count"] == 8754
    assert r["results"]["scaffold_level"]["eligible_query_count"] == 7944
    for scope in ("entity_level", "scaffold_level"):
        x = r["results"][scope]
        for metric in ("hit@1", "hit@5", "hit@10", "mrr@10"):
            ci = x["bootstrap_ci_95"][metric]
            assert ci["ci_low"] <= x[metric] <= ci["ci_high"]
            assert ci["n_resamples"] == 1000


def test_10k_rich_knowledge_stats():
    stats = json.loads(Path("data/pubchem_100k/knowledge_10k_rich_stats.json").read_text())
    assert stats == {
        "n_records": 10_000,
        "n_with_assay_rows": 6_758,
        "n_with_pmids": 4_971,
        "n_with_patent_ids": 285,
        "n_with_any_link": 6_760,
    }
    k = json.loads(Path("data/pubchem_100k/knowledge_10k_rich.json").read_text())
    assert k["n_records"] == len(k["records"]) == 10_000
    rec = next(iter(k["records"].values()))
    assert {"bioactivity", "literature", "patents"} <= set(rec)


def test_100k_graph_pretraining_report():
    r = json.loads(Path("reports/scale_graph_pretrain.json").read_text())
    assert r["protocols"]["entity_level"]["n_train_graphs"] == 80000
    assert r["protocols"]["scaffold_level"]["n_train_graphs"] == 74577
    for scope, p in r["protocols"].items():
        assert len(p["runs"]) == 3
        assert p["mean_std"]["hit@1"][0] < r["fingerprint_baseline"][scope]["hit@1"]
        for run in p["runs"]:
            assert "bootstrap_ci_95" in run["eval"]


def test_supervised_gine_gate_and_paired_ci():
    r = json.loads(Path("reports/scale_gine_super_test.json").read_text())
    for scope, p in r["protocols"].items():
        assert p["supervised_mean"]["hit@1"] > p["morgan"]["hit@1"]
        for s in p["per_seed"]:
            assert s["test"]["hit@1"] > p["morgan"]["hit@1"]
    sc = r["protocols"]["scaffold_level"]
    assert sc["gate_passed"] is True
    assert sc["paired_diff_mean_hit1_ci"]["ci_low"] > 0
    assert sc["paired_diff_mean_hit1_ci"]["ci_high"] < 0.2


def test_protocol_audit_and_tanimoto_counterexample():
    a = json.loads(Path("reports/scale_graph_protocol_audit.json").read_text())
    assert a["same_queries"]["entity_level"]["morgan_eligible_query_count"] == 8754
    assert a["same_queries"]["scaffold_level"]["gine_eligible_query_count"] == 7944
    assert a["leakage"]["scaffold_level"]["scaffold_leaks_train_test"] == 0
    assert a["leakage"]["scaffold_level"]["connectivity_blocks_cross_split"] == 6
    t = json.loads(Path("reports/scale_gine_tanimoto_relevance.json").read_text())
    for scope in ("entity_level", "scaffold_level"):
        p = t["protocols"][scope]
        assert p["morgan"]["0.7"]["hit@1"] > p["gine_sup"]["42"]["by_threshold"]["0.7"]["hit@1"]


def test_threshold_constrained_hybrid_test_result():
    r = json.loads(Path("reports/scale_gine_threshold_constrained_test_seed42.json").read_text())["results"]
    assert round(r["constrained"]["same1"] - r["morgan"]["same1"], 4) == 0.1020
    assert r["constrained"]["tani1"] == r["morgan"]["tani1"]
    assert r["constrained"]["same_diff_vs_morgan"]["ci_low"] > 0


def test_v4_multiscaffold_split_and_legacy_preserved():
    old = json.loads(Path("data/pubchem_100k/splits.json").read_text())
    v4 = json.loads(Path("data/pubchem_100k/splits_v4.json").read_text())
    assert v4["entity_split"] == old["entity_split"]
    assert {k: len(v) for k, v in v4["scaffold_split_v4"].items()} == {
        "train": 79961, "val": 10000, "test": 10039,
    }
    aud = json.loads(Path("reports/split_v4_audit.json").read_text())
    assert aud["summary"]["val"]["n_scaffolds"] >= 500
    assert aud["summary"]["val"]["max_scaffold_group_share"] < 0.05
    assert aud["summary"]["test"]["n_scaffolds"] >= 500
    for pair in aud["checks"].values():
        assert all(v == 0 for v in pair.values())


def test_v4_isolation_audit_records_legacy_contamination():
    a = json.loads(Path("reports/split_v4_isolation_audit.json").read_text())
    assert a["alignment"]["val"]["modalities"]["description"] == 10000
    assert a["source_sets_vs_v4"]["old_entity_train"]["overlap_v4_test"] == 8047
    assert a["source_sets_vs_v4"]["old_scaffold_train"]["overlap_v4_val"] == 9005
    assert a["legacy_checkpoint_count"] == 49
    assert a["ord"]["old_ord_train_reactions_containing_v4_test_entities"] == 542
    assert "paused" in a["decision"]


def test_v4_reaction_split_and_candidate_pool():
    r = json.loads(Path("data/reactions/ord_50k/splits_v4.json").read_text())
    assert {k: r["summary"][k]["n_reactions"] for k in ("train", "val", "test")} == {
        "train": 50037, "val": 5587, "test": 3570,
    }
    assert r["summary"]["quarantined"]["n_reactions"] == 11722
    assert all(v == 0 for v in r["product_overlap_between_retained_splits"].values())
    c = json.loads(Path("data/pubchem_100k/v4_candidate_pool.json").read_text())
    assert c["n_candidates"] == 79961
    assert set(c["candidate_ids"]).isdisjoint(
        json.loads(Path("data/pubchem_100k/splits_v4.json").read_text())["scaffold_split_v4"]["val"]
    )


def test_v4_eval_manifest_hashes_and_coverage():
    idx = json.loads(Path("data/eval_v4/index.json").read_text())
    assert idx["directions"]["structure_to_name"]["val"]["valid_query_count"] == 10000
    assert idx["directions"]["structure_to_structure_scaffold"]["val"]["valid_query_count"] == 7791
    assert idx["directions"]["structure_to_structure_scaffold"]["test"]["valid_query_count"] == 8019
    import hashlib
    for direction, parts in idx["directions"].items():
        for split, p in parts.items():
            f = Path("data/eval_v4") / p["file"]
            assert f.exists() and hashlib.sha256(f.read_bytes()).hexdigest() == p["file_sha256"]


def test_v4_protocol_and_initial_from_scratch_baselines():
    p = json.loads(Path("reports/v4_evaluation_protocol.json").read_text())
    assert "macro mean R@1" in p["primary_metric"]
    assert p["seeds"] == [42, 43, 44]
    m = json.loads(Path("reports/v4_morgan_structure_baseline.json").read_text())
    g = json.loads(Path("reports/v4_gine_super_val_seed42.json").read_text())
    assert m["splits"]["val"]["n_valid"] == 7791
    assert m["splits"]["test"]["n_valid"] == 8019
    assert g["val"]["eligible_query_count"] == 7791
    assert g["val"]["hit@1"] > m["splits"]["val"]["hit@1"]
    assert round(g["val"]["hit@1"], 4) == 0.8777
    t = json.loads(Path("reports/v4_gine_super_test.json").read_text())
    assert t["hit@1_mean"] == 0.881531
    assert t["hit@1_mean"] > t["morgan_test_hit@1"]


def test_v4_b1_smoke_checks():
    r = json.loads(Path("reports/v4_b1_smoke.json").read_text())
    assert r["n_sample"] == 1024
    assert r["grad_params"] == 68 and r["n_params_requires_grad"] == 72
    assert r["resume_loss_abs_diff"] == 0.0 and r["reload_max_diff"] == 0.0
    assert r["chunked_retrieval"]["max_chunk_bytes"] == 12800000
    assert r["chunked_retrieval"]["equals_unchunked_top1"]


def test_v4_b2_text_alignment_reports_deid_drop():
    r = json.loads(Path("reports/v4_text_alignment_val.json").read_text())
    assert set(r["variants"]) == {"name", "description", "description_deid"}
    assert r["variants"]["name"]["val"]["name_to_structure"]["hit@1"] == 0.0414
    assert r["variants"]["description"]["val"]["description_to_structure"]["hit@1"] == 0.0138
    assert r["variants"]["description_deid"]["val"]["description_deid_to_structure"]["hit@1"] == 0.0023


def test_v4_b3_image_alignment_finetune_and_style_collapse():
    f = json.loads(Path("reports/v4_image_alignment_val_frozen.json").read_text())
    t = json.loads(Path("reports/v4_image_alignment_val_finetune.json").read_text())
    assert f["val"]["image_to_structure"]["hit@1"] == 0.0016
    assert t["val"]["image_to_structure"]["hit@1"] == 0.1168
    assert t["val"]["structure_to_image"]["hit@1"] == 0.1326
    s = json.loads(Path("reports/v4_image_style_eval.json").read_text())
    assert s["variants"]["rdkit_default_128"]["finetune"]["hit@1_exact"] == 0.0
    e = json.loads(Path("reports/v4_image_error_analysis.json").read_text())
    assert e["categories"]["chirality_stereo_only"] == 25


def test_v4_b4_joint_multimodal_tradeoff():
    j = json.loads(Path("reports/v4_joint_multimodal_val_joint.json").read_text())
    s = json.loads(Path("reports/v4_joint_multimodal_val_joint_scaffold.json").read_text())
    assert j["before"]["name_to_structure"]["hit@1"] == 0.0021
    assert j["after"]["name_to_structure"]["hit@1"] == 0.0846
    assert j["after"]["structure_to_structure_scaffold"]["hit@1"] == 0.6801
    assert s["after"]["structure_to_structure_scaffold"]["hit@1"] == 0.7421
    w = json.loads(Path("reports/v4_joint_multimodal_val_joint_scaffold_w15.json").read_text())
    assert w["after"]["structure_to_structure_scaffold"]["hit@1"] == 0.7799


def test_v4_c3_independent_relevance_gap_and_weak_eval():
    a = json.loads(Path("reports/v4_independent_relevance_audit.json").read_text())
    assert a["n_with_active_samples"] == 5005
    assert a["n_aids_with_ge2_active"] == 1294
    assert a["val_usable_queries"] == 400
    e = json.loads(Path("reports/v4_independent_relevance_eval.json").read_text())["metrics"]
    assert e["gine_sup"]["hit@1"] == 0.165
    assert e["morgan"]["hit@1"] == 0.1575


def test_v4_a4_reaction_specific_baseline():
    r = json.loads(Path("reports/v4_reaction_baseline.json").read_text())
    assert r["total_epochs_effective"] == 200
    assert r["dataset"]["n_train_representatives"] == 1317
    assert r["val"]["recall@1"] == 0.50349
    assert r["test"]["recall@1"] == 0.622409


def test_v4_c1_reaction_overlap_and_structure_impact():
    r = json.loads(Path("reports/v4_c1_reaction_impact.json").read_text())
    assert r["overlap"]["n_in_100k"] == 518
    assert r["overlap"]["n_train_reactions_touching_100k"] == 21823
    assert r["same_scaffold_after_reaction_training"]["hit@1"] == 0.723


def test_v4_c2_knowledge_card_counts_and_deid():
    a = json.loads(Path("reports/v4_knowledge_text_audit.json").read_text())
    assert a["assoc_cards"] == 6760
    assert a["missing_association_entities"] == 93240
    r = json.loads(Path("reports/v4_knowledge_alignment_val.json").read_text())
    assert r["tasks"]["association"]["val_queries"] == 615
    assert r["tasks"]["association"]["val"]["association_to_structure"]["hit@1"] == 0.0098


def test_v4_d3_regression_and_fresh_process():
    r = json.loads(Path("reports/v4_d3_regression_report.json").read_text())
    assert r["manifest"]["errors"] == []
    assert r["metric_recompute"]["matches_reported"] is True
    assert r["tie"]["tied_top1"] == 17
    assert r["fresh_process_spot_check"]["hit@1"] == 0.877679
    assert r["rdkit_regression"]["exit_code"] == 0


def test_v4_d2_tie_aware_test_evaluation():
    r = json.loads(Path("reports/v4_d2_unified_eval.json").read_text())
    assert r["n_queries"] == 8019
    assert r["tie_aware"]["seed_hit1_mean"] == 0.881781
    assert r["tie_aware"]["morgan_hit1"] == 0.723033
    assert r["tie_aware"]["n_queries_with_tied_top1"] == 664
    assert r["tie_aware"]["query_bootstrap_ci95"][0] > 0


def test_v4_d1_frozen_bundle_hashes_and_seeds():
    b = json.loads(Path("reports/v4_frozen_bundle.json").read_text())
    assert b["seeds"] == [42, 43, 44]
    assert "no unified model passed" in b["status"]
    assert b["weights"]["gine_sup_seed42"]["sha256"] == "3b60bd42f2a87fbfaf052aadb3df1c67e4ce2d73423aa34dfbc6a661520a38c4"


def test_v4_a4_ocsr_subset_baseline():
    r = json.loads(Path("reports/v4_ocsr_baseline.json").read_text())
    assert r["n_images"] == 1000 and r["coverage"] == 0.1
    assert r["valid_smiles_rate"] == 0.999
    assert r["exact_canonical_match_rate"] == 0.904
    assert r["fingerprint_retrieval_top1_accuracy"] == 0.964
