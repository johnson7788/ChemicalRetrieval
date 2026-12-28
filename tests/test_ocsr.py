from chemretrieval.dataset import Dataset
from chemretrieval.ocsr import evaluate_ocsr_predictions


def _entities():
    return Dataset.load("data/sample").entities[:4]


def test_perfect_ocsr_predictions_hit_all_metrics():
    entities = _entities()
    records = [
        {"entity_id": e.entity_id, "predicted_smiles": e.canonical_smiles}
        for e in entities
    ]
    report = evaluate_ocsr_predictions(Dataset.load("data/sample"), records)
    assert report["n_images"] == 4
    assert report["valid_smiles_rate"] == 1.0
    assert report["exact_canonical_match_rate"] == 1.0
    assert report["exact_lookup_top1_accuracy"] == 1.0
    assert report["fingerprint_retrieval_top1_accuracy"] == 1.0
    assert report["fingerprint_retrieval_top5_accuracy"] == 1.0
    assert report["failure_count"] == 0


def test_invalid_and_wrong_predictions_are_counted_as_failures():
    ds = Dataset.load("data/sample")
    entities = _entities()
    records = [
        {"entity_id": entities[0].entity_id, "predicted_smiles": entities[0].canonical_smiles},
        {"entity_id": entities[1].entity_id, "predicted_smiles": "not-a-smiles"},
        {"entity_id": entities[2].entity_id, "predicted_smiles": None, "error": "PREDICT_FAILED"},
        {"entity_id": entities[3].entity_id, "predicted_smiles": "CCO"},
    ]
    report = evaluate_ocsr_predictions(ds, records)
    assert report["n_images"] == 4
    assert report["valid_smiles"] == 2
    assert report["valid_smiles_rate"] == 0.5
    assert report["exact_canonical_match_rate"] == 0.25
    assert report["exact_lookup_top1_accuracy"] == 0.25
    assert report["failure_count"] >= 3
    invalid = [d for d in report["details"] if d["entity_id"] == entities[1].entity_id][0]
    assert invalid["valid"] is False and "error" in invalid
    missing = [d for d in report["details"] if d["entity_id"] == entities[2].entity_id][0]
    assert missing["error"] == "PREDICT_FAILED"
