#!/usr/bin/env python3
"""A2 audit: V4 split task alignment and old-weight/ORD contamination for V4."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Iterable

from chemretrieval.reaction_data import load_reaction_seed


def _overlap(a: Iterable[str], b: set[str]) -> list[str]:
    return sorted(set(a) & b)


def main() -> None:
    root = Path("data/pubchem_100k")
    v4 = json.loads((root / "splits_v4.json").read_text())
    sp_v4 = v4["scaffold_split_v4"]
    sets = {k: set(v) for k, v in sp_v4.items()}
    entities = [json.loads(l) for l in (root / "entities.jsonl").open()]
    all_ids = {e["entity_id"] for e in entities}
    assert len(all_ids) == 100000
    assert set().union(*sets.values()) == all_ids
    assert all(not (sets[a] & sets[b]) for a, b in (("train", "val"), ("train", "test"), ("val", "test")))

    # modality / knowledge alignment per V4 split
    per_mod = {k: defaultdict(set) for k in sets}
    rec_count = {k: 0 for k in sets}
    unknown = 0
    for line in (root / "modalities.jsonl").open():
        m = json.loads(line)
        for k, ids in sets.items():
            if m["entity_id"] in ids:
                per_mod[k][m["modality"]].add(m["entity_id"])
                rec_count[k] += 1
                break
        else:
            unknown += 1
    knowledge = json.loads((root / "knowledge.json").read_text())["records"]
    rich = json.loads((root / "knowledge_10k_rich.json").read_text())["records"]
    mod_summary = {
        k: {
            "entities": len(sets[k]),
            "records": rec_count[k],
            "modalities": {m: len(ids) for m, ids in sorted(per_mod[k].items())},
            "knowledge_records": sum(e in knowledge for e in sets[k]),
            "rich_knowledge_records": sum(e in rich for e in sets[k]),
        }
        for k in ("train", "val", "test")
    }
    assert unknown == 0
    for k in ("train", "val", "test"):
        expected = len(sets[k])
        for m in ("structure", "name", "image", "description"):
            assert mod_summary[k]["modalities"].get(m, 0) == expected
        assert mod_summary[k]["knowledge_records"] == expected

    old = json.loads((root / "splits.json").read_text())
    sample = json.loads(Path("data/sample/splits.json").read_text())
    source_sets = {
        "old_entity_train": old["entity_split"]["train"],
        "old_entity_val": old["entity_split"]["val"],
        "old_entity_test": old["entity_split"]["test"],
        "old_scaffold_train": old["scaffold_split"]["train"],
        "old_scaffold_val": old["scaffold_split"]["val"],
        "old_scaffold_test": old["scaffold_split"]["test"],
        "sample_entity_train": sample["entity_split"]["train"],
        "sample_scaffold_train": sample["scaffold_split"]["train"],
    }
    sources_audit = {}
    leak_ids = {}
    for name, values in source_sets.items():
        sv = set(values)
        sources_audit[name] = {
            "n": len(sv),
            "overlap_v4_val": len(sv & sets["val"]),
            "overlap_v4_test": len(sv & sets["test"]),
        }
        for part in ("val", "test"):
            ov = _overlap(values, sets[part])
            if ov:
                leak_ids[f"{name}__v4_{part}"] = ov

    # what weights derive from these sources (all legacy checkpoints)
    pt = sorted(str(p) for p in Path("artifacts").rglob("*.pt"))
    legacy_weight_dirs = sorted({p.split("/")[1] for p in pt})
    legacy_total = len(pt)

    # ORD overlap and old ORD split contamination
    rs = load_reaction_seed("data/reactions/ord_50k", featurize=False)
    smi_entity = {e["canonical_smiles"]: e["entity_id"] for e in entities}
    split_of = {e: k for k, v in sets.items() for e in v}
    ord_mols, react_mols, prod_mols = set(), set(), set()
    old_ord_split = {rid: k for k, v in rs.splits.items() for rid in v}
    v4_reaction_ids = {"val": set(), "test": set()}
    old_train_v4_test_reactions = set()
    for r in rs.reactions:
        ord_mols |= set(r.reactants) | set(r.products)
        react_mols |= set(r.reactants)
        prod_mols |= set(r.products)
        ents = {smi_entity[s] for s in (r.reactants + r.products) if s in smi_entity}
        for part in ("val", "test"):
            if any(split_of[e] == part for e in ents):
                v4_reaction_ids[part].add(r.reaction_id)
        if any(split_of.get(smi_entity.get(s, ""), "") == "test" for s in (r.reactants + r.products)) and old_ord_split[r.reaction_id] == "train":
            old_train_v4_test_reactions.add(r.reaction_id)
    ord_in100k = ord_mols & set(smi_entity)
    ord_split_counts = defaultdict(int)
    for s in ord_in100k:
        ord_split_counts[split_of[smi_entity[s]]] += 1
    ord_report = {
        "n_reactions": len(rs.reactions),
        "n_unique_molecules": len(ord_mols),
        "n_unique_reactants": len(react_mols),
        "n_unique_products": len(prod_mols),
        "n_molecules_in_100k": len(ord_in100k),
        "molecules_in_100k_by_v4_split": dict(ord_split_counts),
        "n_v4_val_reactions": len(v4_reaction_ids["val"]),
        "n_v4_test_reactions": len(v4_reaction_ids["test"]),
        "old_ord_train_reactions_containing_v4_test_entities": len(old_train_v4_test_reactions),
        "old_ord_train_reactions_containing_v4_val_entities": len(
            v4_reaction_ids["val"] & {rid for rid, k in old_ord_split.items() if k == "train"}
        ),
    }
    leak_ids["old_ord_train_reactions_containing_v4_test_entities"] = sorted(old_train_v4_test_reactions)

    # candidate / negative files currently only exist for legacy sample split
    legacy_neg = Path("data/sample/hard_negatives_train.jsonl")
    neg_note = {
        "legacy_sample_negative_file_exists": legacy_neg.exists(),
        "legacy_sample_negative_file": str(legacy_neg) if legacy_neg.exists() else None,
        "v4_100k_candidate_or_negative_file_exists": False,
        "note": "must build V4 candidate/negative pools from V4 train only; not yet created",
    }

    report = {
        "name": "split-v4-isolation-audit-v1",
        "dataset": "data/pubchem_100k/splits_v4.json",
        "alignment": mod_summary,
        "source_sets_vs_v4": sources_audit,
        "legacy_checkpoint_count": legacy_total,
        "legacy_weight_dirs": legacy_weight_dirs,
        "legacy_weight_status": "all legacy checkpoints contaminated: old entity/scaffold train sets contain V4 val/test; must retrain from scratch for V4",
        "ord": ord_report,
        "negatives": neg_note,
        "decision": "V4 training is paused until V4-consistent reaction split and fresh V4-only weights/candidates are built; legacy weights cannot be used as initialization for V4 evaluation claims",
    }
    Path("reports/split_v4_isolation_audit.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    Path("reports/split_v4_leakage_ids.json").write_text(
        json.dumps(leak_ids, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print("wrote audit; leakage id buckets:", len(leak_ids))


if __name__ == "__main__":
    main()
