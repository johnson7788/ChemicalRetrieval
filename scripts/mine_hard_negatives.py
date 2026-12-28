#!/usr/bin/env python3
"""Mine task-aware hard negatives from the training split and save JSONL."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from chemretrieval.dataset import Dataset
from chemretrieval.hard_negatives import mine_hard_negatives


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/sample"))
    parser.add_argument("--split", default="train")
    parser.add_argument("--out", type=Path, default=Path("data/sample/hard_negatives_train.jsonl"))
    parser.add_argument("--summary", type=Path, default=Path("reports/hard_negatives_train.json"))
    parser.add_argument("--min-tanimoto", type=float, default=0.4)
    parser.add_argument("--image-threshold", type=float, default=0.8)
    parser.add_argument("--max-per-query", type=int, default=10)
    args = parser.parse_args()

    ds = Dataset.load(args.data)
    splits_path = args.data / "splits.json"
    scope = None
    if splits_path.exists():
        splits = json.loads(splits_path.read_text(encoding="utf-8"))
        scope = splits.get("entity_split", {}).get(args.split)
        if scope is None:
            raise SystemExit(f"split {args.split!r} not found in {splits_path}")
    mined = mine_hard_negatives(
        ds,
        entity_ids=scope,
        data_dir=args.data,
        min_tanimoto=args.min_tanimoto,
        image_similarity_threshold=args.image_threshold,
        max_per_query=args.max_per_query,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as fh:
        for row in mined["pairs"]:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    args.summary.parent.mkdir(parents=True, exist_ok=True)
    args.summary.write_text(
        json.dumps(mined, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(mined["counts"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
