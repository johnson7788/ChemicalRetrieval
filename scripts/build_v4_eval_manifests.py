#!/usr/bin/env python3
"""Build frozen V4 evaluation query manifests for six cross-modal directions + scaffold."""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path("data/pubchem_100k")
OUT = Path("data/eval_v4")


def _sha(s: str) -> str:
    return hashlib.sha256(s.encode()).hexdigest()


def _ids_sha(ids: list[str]) -> str:
    return _sha("\n".join(ids))


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    v4 = json.loads((ROOT / "splits_v4.json").read_text())
    sp = v4["scaffold_split_v4"]
    all_ids = sorted(v4["scaffold_by_entity"])
    all_sha = _ids_sha(all_ids)

    vals = {k: {} for k in ("structure", "name", "description", "image")}
    for line in (ROOT / "modalities.jsonl").open():
        m = json.loads(line)
        if m["modality"] in vals:
            vals[m["modality"]][m["entity_id"]] = m["value"]
    for k in vals:
        assert set(vals[k]) == set(all_ids)

    # image content duplicates (not just path)
    image_hash = {}
    for eid, rel in vals["image"].items():
        image_hash[eid] = hashlib.sha256((ROOT / rel).read_bytes()).hexdigest()
    assert len(set(image_hash.values())) == 100000

    groups = {}
    for mod in ("name", "description"):
        g = defaultdict(list)
        for e in all_ids:
            g[vals[mod][e]].append(e)
        groups[mod] = g
    img_groups = defaultdict(list)
    for e, h in image_hash.items():
        img_groups[h].append(e)
    # structure is unique by canonical value

    directions = {
        "structure_to_name": ("structure", "name"),
        "name_to_structure": ("name", "structure"),
        "structure_to_description": ("structure", "description"),
        "description_to_structure": ("description", "structure"),
        "structure_to_image": ("structure", "image"),
        "image_to_structure": ("image", "structure"),
    }
    index = {
        "name": "v4-eval-manifest-v1",
        "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "dataset": str(ROOT / "splits_v4.json"),
        "candidate_library": {
            "name": "all_100k",
            "n": len(all_ids),
            "sha256": all_sha,
            "note": "cross-modal includes the same entity because it is the correct target; same-scaffold excludes query self",
        },
        "modality_value_audit": {
            "name_duplicate_values": sum(len(v) > 1 for v in groups["name"].values()),
            "name_ambiguous_entities": sum(len(v) for v in groups["name"].values() if len(v) > 1),
            "description_duplicate_values": sum(len(v) > 1 for v in groups["description"].values()),
            "image_duplicate_hashes": 0,
            "note": "duplicate text values are multi-positive, not excluded",
        },
        "final_test_policy": "scaffold_split_v4.test is the frozen holdout; do not use it for tuning (no model score seen); val is for dev",
        "directions": {},
    }
    for direction, (qm, cm) in directions.items():
        for split in ("val", "test"):
            qids = sp[split]
            positives = {}
            multi = 0
            excluded = defaultdict(list)
            for q in qids:
                text_mod = qm if qm != "structure" else cm
                if text_mod == "name":
                    pos = sorted(groups["name"][vals["name"][q]])
                elif text_mod == "description":
                    pos = sorted(groups["description"][vals["description"][q]])
                elif text_mod == "image":
                    pos = sorted(img_groups[image_hash[q]])
                else:  # structure: unique canonical SMILES
                    pos = [q]
                if not pos:
                    excluded["no_positive"].append(q)
                    continue
                if len(pos) > 1:
                    multi += 1
                positives[q] = pos
            rec = {
                "direction": direction,
                "split": split,
                "query_modality": qm,
                "candidate_modality": cm,
                "candidate_set": "all_100k",
                "candidate_sha256": all_sha,
                "query_ids": qids,
                "positives": positives,
                "multi_positive_queries": multi,
                "excluded": dict(excluded),
                "valid_query_count": len(positives),
                "coverage": round(len(positives) / len(qids), 4),
                "self_in_candidates": False if qm == cm else True,
            }
            fname = f"{direction}_{split}.json"
            p = OUT / fname
            p.write_text(json.dumps(rec, ensure_ascii=False) + "\n", encoding="utf-8")
            rec["file"] = fname
            rec["file_sha256"] = hashlib.sha256(p.read_bytes()).hexdigest()
            index["directions"].setdefault(direction, {})[split] = {
                k: rec[k] for k in ("candidate_set", "candidate_sha256", "valid_query_count", "coverage",
                                     "multi_positive_queries", "file", "file_sha256")
            }
            index["directions"][direction][split]["excluded_counts"] = {k: len(v) for k, v in excluded.items()}
            print(direction, split, rec["valid_query_count"], rec["coverage"], multi)

    # same-scaffold structure retrieval
    sc = v4["scaffold_by_entity"]
    sg = defaultdict(list)
    for e in all_ids:
        sg[sc[e]].append(e)
    direction = "structure_to_structure_scaffold"
    for split in ("val", "test"):
        qids = sp[split]
        pos = {}
        excluded = defaultdict(list)
        for q in qids:
            p = sorted(x for x in sg[sc[q]] if x != q)
            if not p:
                excluded["no_other_same_scaffold"].append(q)
            else:
                pos[q] = p
        rec = {
            "direction": direction, "split": split, "query_modality": "structure",
            "candidate_modality": "structure", "candidate_set": "all_100k", "candidate_sha256": all_sha,
            "query_ids": qids, "positives": pos, "multi_positive_queries": len(pos),
            "excluded": dict(excluded), "valid_query_count": len(pos),
            "coverage": round(len(pos) / len(qids), 4), "self_in_candidates": False,
        }
        fname = f"{direction}_{split}.json"; p = OUT / fname
        p.write_text(json.dumps(rec, ensure_ascii=False) + "\n", encoding="utf-8")
        index["directions"].setdefault(direction, {})[split] = {
            k: rec[k] for k in ("candidate_set", "candidate_sha256", "valid_query_count", "coverage",
                                 "multi_positive_queries")
        } | {"file": fname, "file_sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
             "excluded_counts": {k: len(v) for k, v in excluded.items()}}
        print(direction, split, rec["valid_query_count"], rec["coverage"])
    # candidate library persisted separately to avoid repeating in every file
    clp = OUT / "candidate_library.json"
    clp.write_text(
        json.dumps({"name": "all_100k", "n": len(all_ids), "sha256": all_sha, "candidate_ids": all_ids},
                   ensure_ascii=False) + "\n", encoding="utf-8"
    )
    index["candidate_library"].update(
        {"file": "candidate_library.json", "file_sha256": hashlib.sha256(clp.read_bytes()).hexdigest()}
    )
    multi_name_eids = {e for v in groups["name"].values() if len(v) > 1 for e in v}
    index["modality_value_audit"]["duplicate_name_entities_in_val"] = sum(
        e in multi_name_eids for e in sp["val"]
    )
    index["modality_value_audit"]["duplicate_name_entities_in_test"] = sum(
        e in multi_name_eids for e in sp["test"]
    )
    (OUT / "index.json").write_text(json.dumps(index, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("wrote", OUT / "index.json")


if __name__ == "__main__":
    main()
