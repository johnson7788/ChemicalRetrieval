#!/usr/bin/env python3
"""Link the 28 multimodal seed entities to ORD-50k reactions via canonical SMILES."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

from chemretrieval.dataset import Dataset
from chemretrieval.reaction_data import load_reaction_seed
from chemretrieval.schema import ModalityRecord


def main() -> None:
    ds = Dataset.load("data/sample")
    reactions = load_reaction_seed("data/reactions/ord_50k", featurize=False)
    reaction_by_id = {r.reaction_id: r for r in reactions.reactions}
    by_smiles = defaultdict(list)
    for r in reactions.reactions:
        for smi in set(r.reactants):
            by_smiles[smi].append((r, "reactant"))
        for smi in set(r.products):
            by_smiles[smi].append((r, "product"))

    existing = {m.value for m in ds.modalities if m.modality == "reaction"}
    new_records = []
    links = {}
    for e in ds.entities:
        hits = by_smiles.get(e.canonical_smiles, [])
        if not hits:
            continue
        unique = {}
        for r, role in hits:
            unique.setdefault(r.reaction_id, {"reaction": r, "roles": set()})["roles"].add(role)
        ordered = sorted(unique.values(), key=lambda x: x["reaction"].reaction_id)
        links[e.entity_id] = {
            "entity_id": e.entity_id,
            "name": e.name,
            "canonical_smiles": e.canonical_smiles,
            "n_reaction_records": len(ordered),
            "n_as_reactant": sum("reactant" in x["roles"] for x in ordered),
            "n_as_product": sum("product" in x["roles"] for x in ordered),
            "reaction_ids": [x["reaction"].reaction_id for x in ordered],
        }
        for x in ordered:
            r = x["reaction"]
            if r.reaction_id not in existing:
                new_records.append(
                    ModalityRecord(
                        entity_id=e.entity_id,
                        modality="reaction",
                        value=r.reaction_id,
                        source="ORD ord_50k; exact canonical SMILES entity link",
                        source_id=r.reaction_id,
                        locator="data/reactions/ord_50k/reactions.jsonl",
                    )
                )

    ds.modalities.extend(new_records)
    # Store only linked reaction records (the full 70,916 reactions remain in ord_50k).
    linked_by_id = {
        rid: reaction_by_id[rid]
        for info in links.values()
        for rid in info["reaction_ids"]
    }
    ds.reactions = [linked_by_id[rid] for rid in sorted(linked_by_id)]
    summary = {
        "name": "chemretrieval-seed-reaction-links-v1",
        "source_dataset": "data/reactions/ord_50k",
        "link_rule": "exact canonical SMILES match against ORD reactants/products",
        "n_seed_entities": len(ds.entities),
        "n_linked_entities": len(links),
        "n_reaction_records_linked": len(links) and sum(
            v["n_reaction_records"] for v in links.values()
        ),
        "n_unique_linked_reactions": len(linked_by_id),
        "coverage_fraction": round(len(links) / len(ds.entities), 4),
        "links": links,
    }
    (Path("data/sample") / "reaction_links.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    ds.metadata["reaction_links"] = "reaction_links.json (exact canonical SMILES to ord_50k)"
    errors = ds.validate()
    if errors:
        raise SystemExit("dataset validation failed: " + "; ".join(errors[:10]))
    ds.save("data/sample")
    cov = ds.coverage()
    (Path("data/sample") / "coverage.json").write_text(
        json.dumps(cov, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({k: v for k, v in summary.items() if k != "links"}, ensure_ascii=False))
    print(json.dumps(cov["modality_coverage"], ensure_ascii=False))
    print("dataset reactions:", len(ds.reactions))
if __name__ == "__main__":
    main()
