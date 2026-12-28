"""Evaluate predicted OCSR SMILES with exact lookup and fingerprint retrieval."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

from .dataset import Dataset
from .fingerprints import MorganEncoder, tanimoto_matrix
from .normalize import InvalidStructureError, standardize_smiles
from .retrieval.indexes import ExactIndex


def evaluate_ocsr_predictions(
    dataset: Dataset,
    records: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    """Compare OCSR outputs to ground truth using two retrieval routes.

    ``records`` has one dict per image with ``entity_id`` and ``predicted_smiles``.
    Invalid predictions are counted separately; they never silently match.
    """

    by_id = dataset.entity_by_id()
    ids = [e.entity_id for e in dataset.entities]
    index_of = {eid: i for i, eid in enumerate(ids)}
    encoder = MorganEncoder()
    matrix = encoder.encode_entities(dataset.entities)
    exact = ExactIndex(dataset.entities)
    details: list[dict[str, Any]] = []
    n = len(records)
    for record in records:
        eid = record.get("entity_id")
        if eid not in by_id:
            details.append({"entity_id": eid, "error": "UNKNOWN_ENTITY"})
            continue
        target = by_id[eid]
        pred_raw = record.get("predicted_smiles")
        if pred_raw is None:
            details.append(
                {
                    "entity_id": eid,
                    "name": target.name,
                    "predicted_smiles": None,
                    "valid": False,
                    "error": record.get("error") or "NO_PREDICTION",
                }
            )
            continue
        try:
            canonical = standardize_smiles(pred_raw)
        except InvalidStructureError as exc:
            details.append(
                {
                    "entity_id": eid,
                    "name": target.name,
                    "predicted_smiles": pred_raw,
                    "valid": False,
                    "error": str(exc),
                }
            )
            continue

        fp = encoder.encode_smiles(canonical)
        scores = tanimoto_matrix(fp, matrix)
        order = np.argsort(-scores, kind="stable")
        best_id = ids[int(order[0])]
        top5 = [ids[int(i)] for i in order[:5]]
        target_rank = int(np.where(order == index_of[eid])[0][0]) + 1
        exact_hits = exact.search(canonical)
        details.append(
            {
                "entity_id": eid,
                "name": target.name,
                "predicted_smiles": pred_raw,
                "canonical_predicted_smiles": canonical,
                "valid": True,
                "exact_canonical_match": canonical == standardize_smiles(target.canonical_smiles),
                "exact_lookup_top1_correct": bool(exact_hits and exact_hits[0].entity_id == eid),
                "fingerprint_top1_correct": best_id == eid,
                "fingerprint_top5_correct": eid in top5,
                "fingerprint_target_rank": target_rank,
                "tanimoto_to_truth": round(float(scores[index_of[eid]]), 6),
                "nearest_entity_id": best_id,
                "nearest_name": by_id[best_id].name,
            }
        )

    valid = [d for d in details if d.get("valid")]
    n_valid = len(valid)
    mean_tanimoto = (
        round(float(np.mean([d["tanimoto_to_truth"] for d in valid])), 6)
        if valid
        else None
    )
    failures = [
        d
        for d in details
        if d.get("valid") and not d.get("fingerprint_top1_correct")
    ] + [d for d in details if not d.get("valid")]
    return {
        "n_images": n,
        "valid_smiles": n_valid,
        "valid_smiles_rate": round(n_valid / n, 6) if n else None,
        "exact_canonical_match_rate": round(
            sum(bool(d.get("exact_canonical_match")) for d in valid) / n, 6
        )
        if n
        else None,
        "exact_lookup_top1_accuracy": round(
            sum(bool(d.get("exact_lookup_top1_correct")) for d in valid) / n, 6
        )
        if n
        else None,
        "fingerprint_retrieval_top1_accuracy": round(
            sum(bool(d.get("fingerprint_top1_correct")) for d in valid) / n, 6
        )
        if n
        else None,
        "fingerprint_retrieval_top5_accuracy": round(
            sum(bool(d.get("fingerprint_top5_correct")) for d in valid) / n, 6
        )
        if n
        else None,
        "mean_tanimoto_to_truth": mean_tanimoto,
        "failure_count": len(failures),
        "failure_examples": failures,
        "details": details,
    }
