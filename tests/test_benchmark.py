import json
from pathlib import Path

import pytest

from chemretrieval.benchmark import render_markdown, run_benchmark


def test_prototype_benchmark_is_reproducible():
    config = json.loads(Path("benchmarks/prototype_v1.json").read_text(encoding="utf-8"))
    report = run_benchmark("data/sample", config)
    assert report["dataset"]["entity_count"] == 28
    assert report["dataset"]["scaffold_count"] == 7
    assert report["exact"]["n_queries"] == 56
    assert report["exact"]["top1_accuracy"] == 1.0
    assert report["exact"]["mrr"] == 1.0
    assert report["exact"]["errors"] == []
    assert report["similarity_scaffold"]["n_queries"] == 24
    assert report["similarity_scaffold"]["n_skipped_no_relevant"] == 4
    assert report["similarity_scaffold"]["recall@10"] == pytest.approx(0.726191)
    assert report["similarity_scaffold"]["mrr"] == pytest.approx(0.963542)
    assert all(not row["self_in_ranking"] for row in report["similarity_per_query"])
    assert report["substructure"]["n_queries"] == 6
    assert report["substructure"]["set_match_rate"] == 1.0
    assert report["invalid_input"]["n_tests"] == 10
    assert report["invalid_input"]["pass_rate"] == 1.0
    assert report["index_sizes"]["entities_indexed"] == 28
    assert report["index_sizes"]["fingerprint_matrix_shape"] == [28, 2048]
    assert report["vector_index_smoke"]["top1_is_index_row_0"] is True
    assert "baseline" in report["overall"]["status"]
    md = render_markdown(report)
    assert "# chemretrieval-prototype-v1 benchmark" in md
    assert "top1_accuracy" in md
    assert "相似检索" in md
