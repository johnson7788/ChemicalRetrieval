#!/usr/bin/env python3
"""Generate deterministic entity/scaffold split manifests and leakage reports."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from chemretrieval.dataset import Dataset
from chemretrieval.normalize import scaffold_smiles
from chemretrieval.splits import (
    assign_entity_split,
    assign_scaffold_split,
    check_leakage,
    splits_to_dict,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/sample"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    ds = Dataset.load(args.data)
    errors = ds.validate()
    if errors:
        raise SystemExit("dataset is invalid:\n" + "\n".join(errors))
    scaffold_by_entity = {
        e.entity_id: (scaffold_smiles(e.canonical_smiles) or "__ACYCLIC__")
        for e in ds.entities
    }
    entity_split = assign_entity_split([e.entity_id for e in ds.entities], seed=args.seed)
    scaffold_split = assign_scaffold_split(ds.entities, seed=args.seed)
    entity_checks = check_leakage(entity_split)
    scaffold_checks = check_leakage(
        scaffold_split, scaffold_by_entity=scaffold_by_entity
    )
    manifest = {
        "dataset": str(args.data),
        "seed": args.seed,
        "fractions": [0.8, 0.1, 0.1],
        "entity_split": splits_to_dict(entity_split),
        "scaffold_split": splits_to_dict(scaffold_split),
        "scaffold_by_entity": scaffold_by_entity,
        "checks": {
            "entity_split": entity_checks,
            "scaffold_split": scaffold_checks,
        },
        "summary": {
            "entity_split_sizes": {k: len(v) for k, v in entity_split.items()},
            "scaffold_split_sizes": {k: len(v) for k, v in scaffold_split.items()},
            "scaffold_count": len(set(scaffold_by_entity.values())),
        },
    }
    output = args.output or args.data / "splits.json"
    output.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest["summary"], ensure_ascii=False, indent=2))
    print(json.dumps(manifest["checks"], ensure_ascii=False, indent=2))
    assert not manifest["checks"]["entity_split"]["entity_leaks"]
    assert not manifest["checks"]["scaffold_split"]["entity_leaks"]
    assert not manifest["checks"]["scaffold_split"]["scaffold_leaks"]


if __name__ == "__main__":
    main()
