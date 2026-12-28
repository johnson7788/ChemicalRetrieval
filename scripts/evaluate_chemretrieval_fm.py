#!/usr/bin/env python3
"""Load one ChemRetrievalFM checkpoint and evaluate all task families."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from chemretrieval.dataset import Dataset
from chemretrieval.knowledge import KnowledgeStore
from chemretrieval.reaction_data import load_reaction_seed
from chemretrieval.training.alignment import build_alignment_data
from chemretrieval.training.multitask import build_multitask_data
from chemretrieval.training.unified import (
    evaluate_unified,
    load_unified_checkpoint,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("artifacts/chemretrieval_fm/entity_level_seed42.pt"),
    )
    parser.add_argument("--data", type=Path, default=Path("data/sample"))
    parser.add_argument("--reactions", type=Path, default=Path("data/reactions/ord_seed"))
    parser.add_argument("--out", type=Path, default=Path("reports/chemretrieval_fm_checkpoint_eval.json"))
    args = parser.parse_args()

    model, payload = load_unified_checkpoint(args.checkpoint)
    protocol = payload["extra"]["protocol"]
    split = json.loads((args.data / "splits.json").read_text(encoding="utf-8"))[
        "entity_split" if protocol == "entity_level" else "scaffold_split"
    ]
    ds = Dataset.load(args.data)
    store = KnowledgeStore.load(args.data / "knowledge.json")
    ids = [e.entity_id for e in ds.entities]
    idx_of = {eid: i for i, eid in enumerate(ids)}
    mt = build_multitask_data(ds, store)
    reaction_seed = load_reaction_seed(args.reactions)
    gallery = build_alignment_data(ds, args.data, ids, scaffold_vocab={})
    val_alignment = build_alignment_data(ds, args.data, split["val"], scaffold_vocab={})
    test_alignment = build_alignment_data(ds, args.data, split["test"], scaffold_vocab={})
    result = evaluate_unified(
        model,
        mt,
        test_alignment,
        val_alignment,
        gallery,
        reaction_seed,
        test_indices=[idx_of[eid] for eid in split["test"]],
        val_indices=[idx_of[eid] for eid in split["val"]],
    )
    result["checkpoint"] = str(args.checkpoint)
    result["protocol"] = protocol
    result["seed"] = payload["extra"].get("seed")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"loaded {args.checkpoint} (protocol={protocol})")
    print("test cross-modal:", {k: round(v["recall@1"], 3) for k, v in result["cross_modal"]["test"]["directions"].items()})
    print("test similarity:", result["similarity_and_attributes_and_knowledge"]["test"]["similarity_retrieval"])
    print("test knowledge:", result["similarity_and_attributes_and_knowledge"]["test"]["knowledge_retrieval"])
    print("test reaction:", {k: result["reaction"]["test"][k] for k in ("n_reactions", "recall@1", "recall@5")})
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
