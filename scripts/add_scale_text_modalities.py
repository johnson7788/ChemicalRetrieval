#!/usr/bin/env python3
"""Add property-derived description text and property-only knowledge cards to 100k dataset."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from chemretrieval.dataset import Dataset
from chemretrieval.schema import ModalityRecord


def _fmt(value) -> str:
    if value is None:
        return "NA"
    if isinstance(value, float):
        return f"{value:.3g}"
    return str(value)


def describe(entity) -> str:
    p = entity.properties
    bits = [
        f"{entity.name} (PubChem CID {entity.source_id}) is a small molecule "
        f"with molecular formula {entity.molecular_formula or 'NA'} and "
        f"molecular weight {_fmt(entity.molecular_weight)} g/mol."
    ]
    numeric = [
        ("XLogP", "predicted XLogP"),
        ("TPSA", "topological polar surface area"),
        ("HBondDonorCount", "hydrogen-bond donors"),
        ("HBondAcceptorCount", "hydrogen-bond acceptors"),
        ("RotatableBondCount", "rotatable bonds"),
    ]
    claims = [f"{label} {_fmt(p.get(key))}" for key, label in numeric if p.get(key) is not None]
    if claims:
        bits.append("PubChem computed properties: " + "; ".join(claims) + ".")
    return " ".join(bits)


def main() -> None:
    root = Path("data/pubchem_100k")
    ds = Dataset.load(root)
    already = {m.entity_id for m in ds.modalities if m.modality == "description"}
    if already:
        print(f"description already present for {len(already)} entities; skipping append")
    else:
        for e in ds.entities:
            ds.modalities.append(
                ModalityRecord(
                    entity_id=e.entity_id,
                    modality="description",
                    value=describe(e),
                    source="derived from PubChem SDF bulk properties",
                    source_id=e.source_id,
                )
            )

    now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    records = {}
    for e in ds.entities:
        records[e.entity_id] = {
            "entity_id": e.entity_id,
            "name": e.name,
            "cid": e.source_id,
            "properties": {
                "molecular_formula": e.molecular_formula,
                "molecular_weight": e.molecular_weight,
                "iupac_name": e.iupac_name,
                **e.properties,
            },
            "bioactivity": {},
            "literature": {},
            "patents": {},
            "knowledge_level": "property_only",
            "source": "PubChem SDF bulk properties",
        }
    knowledge = {
        "name": "chemretrieval-knowledge-100k-v1",
        "retrieved_at": now,
        "source": "PubChem SDF bulk properties (no BioAssay/literature/patent fetch)",
        "license_note": "PubChem data are NCBI/NLM public data; preserve per-record attribution.",
        "n_records": len(records),
        "records": records,
    }
    (root / "knowledge.json").write_text(
        json.dumps(knowledge, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    ds.metadata["description_generation"] = "template from actual PubChem SDF properties (not literature text)"
    ds.metadata["knowledge_cards"] = "knowledge.json; property_only; activity/literature/patent not fetched for 100k"
    errors = ds.validate()
    if errors:
        raise SystemExit("dataset validation failed: " + "; ".join(errors[:10]))
    ds.save(root)
    cov = ds.coverage()
    (root / "coverage.json").write_text(
        json.dumps(cov, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print("modalities", len(ds.modalities), "entities", len(ds.entities))
    print(json.dumps(cov["modality_coverage"], ensure_ascii=False))
    print("knowledge records", len(records))


if __name__ == "__main__":
    main()
