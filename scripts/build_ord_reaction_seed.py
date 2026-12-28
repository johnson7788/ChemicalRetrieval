#!/usr/bin/env python3
"""Build a small real reaction seed from one ORD parquet shard.

Source: https://huggingface.co/datasets/open-reaction-database/ord-data
License: CC-BY-SA-4.0 (data). Requires optional deps: pyarrow, ord-schema.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import urllib.request
from collections import Counter
from pathlib import Path

from chemretrieval.normalize import standardize_smiles
from chemretrieval.schema import ReactionRecord
from chemretrieval.splits import assign_entity_split

SOURCE_URL = (
    "https://huggingface.co/datasets/open-reaction-database/ord-data/resolve/main/"
    "data/00/ord_dataset-00005539a1e04c809a9a78647bea649c.parquet"
)
SOURCE_SHA256 = "5326c1f79ef6a71e6b2a91cbd07cd8521049427df79307686c7c4f44eb16b53a"


def _smiles(compound) -> str | None:
    for identifier in compound.identifiers:
        # CompoundIdentifier.SMILES == 2 in the ORD schema.
        if int(identifier.type) == 2 and identifier.value:
            return identifier.value
    return None


def _canonical_or_none(smiles: str | None) -> str | None:
    if not smiles:
        return None
    try:
        return standardize_smiles(smiles)
    except ValueError:
        return None


def extract_reactions(parquet: Path):
    import pyarrow.parquet as pq
    from ord_schema.proto import reaction_pb2

    table = pq.read_table(parquet)
    records: list[ReactionRecord] = []
    skipped: Counter[str] = Counter()
    for i in range(table.num_rows):
        message = reaction_pb2.Reaction()
        message.ParseFromString(table["reaction"][i].as_py())
        desired = []
        for outcome in message.outcomes:
            for product in outcome.products:
                if product.is_desired_product:
                    desired.append(product)
        if len(desired) != 1:
            skipped[f"desired_products={len(desired)}"] += 1
            continue
        product_raw = _smiles(desired[0])
        product = _canonical_or_none(product_raw)
        if product is None:
            skipped["invalid_or_missing_product"] += 1
            continue

        reactants: list[str] = []
        solvents: list[str] = []
        catalysts: list[str] = []
        reagents: list[str] = []
        for input_ in message.inputs.values():
            for component in input_.components:
                raw = _smiles(component)
                if not raw:
                    continue
                canonical = _canonical_or_none(raw)
                if canonical is None:
                    skipped["invalid_component_smiles"] += 1
                    continue
                role = int(component.reaction_role)
                if role == int(reaction_pb2.ReactionRole.REACTANT):
                    reactants.append(canonical)
                elif role == int(reaction_pb2.ReactionRole.SOLVENT):
                    solvents.append(canonical)
                elif role == int(reaction_pb2.ReactionRole.CATALYST):
                    catalysts.append(canonical)
                elif role == int(reaction_pb2.ReactionRole.REAGENT):
                    reagents.append(canonical)
        if not reactants:
            skipped["missing_reactant"] += 1
            continue

        temperature = None
        temp_condition = message.conditions.temperature
        if temp_condition.HasField("setpoint"):
            unit_descriptor = temp_condition.setpoint.DESCRIPTOR.fields_by_name["units"].enum_type
            unit = unit_descriptor.values_by_number.get(int(temp_condition.setpoint.units))
            if unit is not None and unit.name == "CELSIUS":
                temperature = float(temp_condition.setpoint.value)

        yield_percent = None
        for measurement in desired[0].measurements:
            if int(measurement.type) == int(
                reaction_pb2.ProductMeasurement.YIELD
            ):
                try:
                    yield_percent = float(measurement.percentage.value)
                except (ValueError, AttributeError):
                    pass
                break

        conditions = {
            "temperature_c": temperature,
            "solvents": sorted(set(solvents)),
            "catalysts": sorted(set(catalysts)),
            "reagents": sorted(set(reagents)),
            "yield_percent": yield_percent,
        }
        records.append(
            ReactionRecord(
                reaction_id=f"ord:{message.reaction_id}",
                reactants=sorted(set(reactants)),
                products=[product],
                conditions=conditions,
                source="ORD",
                source_id=message.reaction_id,
            )
        )
    records.sort(key=lambda r: r.reaction_id)
    return records, dict(skipped)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("data/reactions/ord_seed"))
    parser.add_argument("--source", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    source = args.source or (args.out / "ord_sample.parquet")
    if not source.exists():
        print(f"downloading {SOURCE_URL}")
        urllib.request.urlretrieve(SOURCE_URL, source)
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    if digest != SOURCE_SHA256:
        raise SystemExit(
            f"source sha256 mismatch: expected {SOURCE_SHA256}, got {digest}"
        )

    records, skipped = extract_reactions(source)
    products = sorted({r.products[0] for r in records})
    product_split = assign_entity_split(products, seed=args.seed)
    product_to_split = {
        product: split
        for split, values in product_split.items()
        for product in values
    }
    reaction_split = {
        split: sorted(
            r.reaction_id
            for r in records
            if product_to_split[r.products[0]] == split
        )
        for split in ("train", "val", "test")
    }

    with (args.out / "reactions.jsonl").open("w", encoding="utf-8") as fh:
        for record in records:
            fh.write(json.dumps(record.to_dict(), ensure_ascii=False, sort_keys=True) + "\n")
    stats = {
        "n_reactions": len(records),
        "n_unique_products": len(products),
        "n_unique_reactants": len({x for r in records for x in r.reactants}),
        "n_unique_solvents": len(
            {x for r in records for x in r.conditions["solvents"]}
        ),
        "n_with_temperature": sum(
            r.conditions["temperature_c"] is not None for r in records
        ),
        "n_with_solvent": sum(bool(r.conditions["solvents"]) for r in records),
        "n_with_yield": sum(
            r.conditions["yield_percent"] is not None for r in records
        ),
        "n_reactants_distribution": dict(
            Counter(len(r.reactants) for r in records)
        ),
        "skipped": skipped,
    }
    manifest = {
        "name": "ord-reaction-seed-v1",
        "source": "Open Reaction Database (ORD) on HuggingFace",
        "source_url": SOURCE_URL,
        "source_file": source.name,
        "source_sha256": digest,
        "license": "CC-BY-SA-4.0",
        "attribution": "Open Reaction Database contributors",
        "n_reactions": len(records),
        "stats": stats,
        "split_seed": args.seed,
        "split_grouping": "product canonical SMILES; no product appears in two splits",
        "split_reaction_counts": {k: len(v) for k, v in reaction_split.items()},
        "split_product_counts": {k: len(v) for k, v in product_split.items()},
    }
    (args.out / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (args.out / "splits.json").write_text(
        json.dumps(
            {
                "reaction_id": reaction_split,
                "product_smiles": product_split,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
