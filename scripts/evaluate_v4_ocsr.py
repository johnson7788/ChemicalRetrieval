#!/usr/bin/env python3
"""A4 OCSR baseline evaluation on a V4 val image subset."""

from __future__ import annotations

import json
from pathlib import Path

from chemretrieval.dataset import Dataset
from chemretrieval.ocsr import evaluate_ocsr_predictions
from chemretrieval.schema import ModalityRecord, MoleculeEntity


def main() -> None:
    ents = [MoleculeEntity.from_dict(json.loads(l)) for l in Path("data/pubchem_100k/entities.jsonl").open()]
    mods = [ModalityRecord.from_dict(json.loads(l)) for l in Path("data/pubchem_100k/modalities.jsonl").open()]
    ds = Dataset(entities=ents, modalities=mods, reactions=[])
    payload = json.loads(Path("data/eval_v4/ocsr_decimer_val_predictions.json").read_text())
    res = evaluate_ocsr_predictions(ds, payload["records"])
    res["model"] = payload["model"]; res["version"] = payload["version"]; res["n_predicted"] = len(payload["records"])
    res["dataset"] = "data/pubchem_100k"; res["split"] = "V4 val deterministic subset (seed 20261226)"
    res["coverage"] = round(res["n_images"] / 10000, 4)
    res["note"] = "1000-image subset of 10,000 V4 val queries; not a full split metric"
    Path("reports/v4_ocsr_baseline.json").write_text(json.dumps(res, ensure_ascii=False, indent=2) + "\n")
    keys = ["n_images", "valid_smiles_rate", "exact_canonical_match_rate", "exact_lookup_top1_accuracy",
            "fingerprint_retrieval_top1_accuracy", "fingerprint_retrieval_top5_accuracy", "mean_tanimoto_to_truth",
            "failure_count", "coverage"]
    print(json.dumps({k: res.get(k) for k in keys}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
