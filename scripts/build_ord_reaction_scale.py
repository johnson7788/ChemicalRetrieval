#!/usr/bin/env python3
"""Build a >=50k reaction expansion set from ORD small shards.

Input list: .data_cache/ord_files.json (HF tree metadata, cached).
Output: data/reactions/ord_50k with reactions, splits, manifest, source file list.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

from chemretrieval.splits import assign_entity_split

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_ord_reaction_seed import extract_reactions  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--files-list", type=Path, default=Path(".data_cache/ord_files.json"))
    parser.add_argument("--download-dir", type=Path, default=Path(".data_cache/ord"))
    parser.add_argument("--out", type=Path, default=Path("data/reactions/ord_50k"))
    parser.add_argument("--target", type=int, default=50_000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    listing = json.loads(args.files_list.read_text())
    listing.sort(key=lambda e: (e["size"], e["path"]))
    records = []
    used = []
    skipped_total: Counter[str] = Counter()
    for e in listing:
        local = args.download_dir / Path(e["path"]).name
        if not local.exists():
            break
        recs, skipped = extract_reactions(local)
        records.extend(recs)
        used.append(
            {
                "path": e["path"],
                "bytes": local.stat().st_size,
                "sha256": hashlib.sha256(local.read_bytes()).hexdigest(),
                "huggingface_url": (
                    "https://huggingface.co/datasets/open-reaction-database/ord-data/"
                    "resolve/main/" + e["path"]
                ),
                "extracted_reactions": len(recs),
            }
        )
        skipped_total.update(skipped)
        print(
            f"{len(used):02d} {local.name} +{len(recs)} total={len(records)}",
            flush=True,
        )
        if len(records) >= args.target:
            break

    # dedupe by reaction_id after deterministic sort
    records.sort(key=lambda r: r.reaction_id)
    before_dedupe = len(records)
    by_id = {r.reaction_id: r for r in records}
    records = [by_id[k] for k in sorted(by_id)]
    if len(records) < args.target:
        raise SystemExit(f"only {len(records)} filtered reactions; need {args.target}")

    products = sorted({r.products[0] for r in records})
    product_split = assign_entity_split(products, seed=args.seed)
    product_to_split = {
        p: s for s, values in product_split.items() for p in values
    }
    reaction_split = {
        s: sorted(
            r.reaction_id for r in records if product_to_split[r.products[0]] == s
        )
        for s in ("train", "val", "test")
    }
    with (args.out / "reactions.jsonl").open("w", encoding="utf-8") as fh:
        for record in records:
            fh.write(json.dumps(record.to_dict(), ensure_ascii=False, sort_keys=True) + "\n")
    (args.out / "source_files.json").write_text(
        json.dumps(used, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    stats = {
        "source_rows_extracted_before_dedupe": before_dedupe,
        "n_reactions": len(records),
        "n_unique_products": len(products),
        "n_unique_reactants": len({x for r in records for x in r.reactants}),
        "n_with_temperature": sum(r.conditions["temperature_c"] is not None for r in records),
        "n_with_solvent": sum(bool(r.conditions["solvents"]) for r in records),
        "n_with_yield": sum(r.conditions["yield_percent"] is not None for r in records),
        "skipped": dict(skipped_total),
    }
    manifest = {
        "name": "ord-reaction-scale-v1",
        "source": "Open Reaction Database (ORD) on HuggingFace",
        "source_dataset": "open-reaction-database/ord-data",
        "license": "CC-BY-SA-4.0",
        "attribution": "Open Reaction Database contributors",
        "target_min_reactions": args.target,
        "n_reactions": len(records),
        "n_unique_products": len(products),
        "n_unique_reactants": len({x for r in records for x in r.reactants}),
        "n_source_files": len(used),
        "n_source_bytes": sum(x["bytes"] for x in used),
        "split_seed": args.seed,
        "split_grouping": "product canonical SMILES; no product appears in two splits",
        "split_reaction_counts": {k: len(v) for k, v in reaction_split.items()},
        "split_product_counts": {k: len(v) for k, v in product_split.items()},
        "stats": stats,
    }
    (args.out / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (args.out / "splits.json").write_text(
        json.dumps(
            {"reaction_id": reaction_split, "product_smiles": product_split},
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(json.dumps(manifest["split_reaction_counts"]), json.dumps(manifest["stats"])[:400])
    print(f"wrote {args.out}: n_reactions={len(records)}")


if __name__ == "__main__":
    main()
