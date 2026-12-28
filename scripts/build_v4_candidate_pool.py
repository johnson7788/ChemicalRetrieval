#!/usr/bin/env python3
"""Build V4 training candidate/negative pool from V4 train only and hash it."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


def main() -> None:
    v4 = json.loads(Path("data/pubchem_100k/splits_v4.json").read_text())
    train = sorted(v4["scaffold_split_v4"]["train"])
    val = set(v4["scaffold_split_v4"]["val"])
    test = set(v4["scaffold_split_v4"]["test"])
    assert not (set(train) & val) and not (set(train) & test) and not (val & test)
    digest = hashlib.sha256("\n".join(train).encode()).hexdigest()
    out = {
        "name": "v4-training-candidate-pool-v1",
        "source_split": "data/pubchem_100k/splits_v4.json:scaffold_split_v4.train",
        "n_candidates": len(train),
        "candidate_ids_sha256": digest,
        "candidate_ids": train,
        "negative_policy": "sample negatives only from candidate_ids, excluding the query (and its positive ids); never val/test",
        "legacy_rejected": ["data/sample/hard_negatives_train.jsonl"],
    }
    Path("data/pubchem_100k/v4_candidate_pool.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print({"n_candidates": len(train), "sha256": digest})


if __name__ == "__main__":
    main()
