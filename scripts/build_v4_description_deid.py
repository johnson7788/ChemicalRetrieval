#!/usr/bin/env python3
"""Create deidentified description text and V4 manifests for the CID/name ablation."""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from pathlib import Path

ROOT = Path("data/pubchem_100k")
OUT = Path("data/eval_v4")


def main() -> None:
    ents = [json.loads(l) for l in (ROOT / "entities.jsonl").open()]
    names, descs = {}, {}
    for line in (ROOT / "modalities.jsonl").open():
        m = json.loads(line)
        if m["modality"] == "name": names[m["entity_id"]] = m["value"]
        elif m["modality"] == "description": descs[m["entity_id"]] = m["value"]
    clean = {}
    for e in ents:
        eid = e["entity_id"]; cid = eid.split("CID")[-1]
        prefix = f"{names[eid]} (PubChem CID {cid}) "
        assert descs[eid].startswith(prefix)
        text = "This compound " + descs[eid][len(prefix):]
        assert names[eid].lower() not in text.lower()
        assert "CID " + cid not in text
        clean[eid] = text
    groups = defaultdict(list)
    for e, t in clean.items(): groups[t].append(e)
    (ROOT / "descriptions_deid.jsonl").write_text(
        "".join(json.dumps({"entity_id": e, "text": clean[e]}, ensure_ascii=False) + "\n" for e in sorted(clean)),
        encoding="utf-8",
    )
    idx = json.loads((OUT / "index.json").read_text())
    all_ids = idx["candidate_library"]["sha256"]
    for base, new in (("structure_to_description", "structure_to_description_deid"),
                      ("description_to_structure", "description_deid_to_structure")):
        for split in ("val", "test"):
            old = json.loads((OUT / f"{base}_{split}.json").read_text())
            qids = old["query_ids"]; positives = {}
            for q in qids:
                positives[q] = sorted(groups[clean[q]])
            rec = {
                "direction": new, "split": split, "query_modality": "structure" if base.startswith("structure") else "description_deid",
                "candidate_modality": "description_deid" if base.startswith("structure") else "structure",
                "candidate_set": "all_100k", "candidate_sha256": all_ids, "query_ids": qids,
                "positives": positives, "multi_positive_queries": sum(len(v) > 1 for v in positives.values()),
                "excluded": {}, "valid_query_count": len(positives), "coverage": 1.0,
                "self_in_candidates": not base.startswith("description_deid"),
            }
            fname = f"{new}_{split}.json"; p = OUT / fname
            p.write_text(json.dumps(rec, ensure_ascii=False) + "\n", encoding="utf-8")
            idx["directions"].setdefault(new, {})[split] = {
                "candidate_set": "all_100k", "candidate_sha256": all_ids,
                "valid_query_count": rec["valid_query_count"], "coverage": 1.0,
                "multi_positive_queries": rec["multi_positive_queries"],
                "file": fname, "file_sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
            }
            print(new, split, len(qids), rec["multi_positive_queries"])
    idx["description_deid"] = {
        "file": "data/pubchem_100k/descriptions_deid.jsonl",
        "n": len(clean), "n_unique_texts": len(groups),
        "n_entities_with_ambiguous_text": sum(len(v) for v in groups.values() if len(v) > 1),
        "n_duplicate_text_groups": sum(len(v) > 1 for v in groups.values()),
        "rule": "replace exact leading 'name (PubChem CID n) ' with 'This compound '; assert no name/CID residue",
    }
    (OUT / "index.json").write_text(json.dumps(idx, ensure_ascii=False, indent=2) + "\n")
    print(idx["description_deid"])


if __name__ == "__main__":
    main()
