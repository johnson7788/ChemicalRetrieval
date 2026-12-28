#!/usr/bin/env python3
"""C2: build de-identified property cards and real-association cards."""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

ROOT = Path("data/pubchem_100k")


def _any_assoc(d):
    b = d.get("bioactivity", {}); l = d.get("literature", {}); p = d.get("patents", {})
    return (b.get("n_assay_rows", 0) > 0 or l.get("n_references", 0) > 0 or p.get("n_patent_ids_listed", 0) > 0)


def _prop_text(d):
    p = d.get("properties", {})
    return (f"Molecular formula {p.get('molecular_formula')}; molecular weight {p.get('molecular_weight')}; "
            f"XLogP {p.get('XLogP')}; TPSA {p.get('TPSA')}; hydrogen-bond donors {p.get('HBondDonorCount')}; "
            f"hydrogen-bond acceptors {p.get('HBondAcceptorCount')}; rotatable bonds {p.get('RotatableBondCount')}.")


def _assoc_text(d):
    b = d.get("bioactivity", {}); l = d.get("literature", {}); p = d.get("patents", {})
    outcomes = ", ".join(f"{k}:{v}" for k, v in sorted(b.get("outcome_counts", {}).items()))
    assays = "; ".join(str(a.get("assay_name")) for a in b.get("active_assay_samples", []) if a.get("assay_name"))
    return (f"BioAssay rows {b.get('n_assay_rows', 0)}; outcomes {outcomes or 'none'}; "
            f"active assay names: {assays or 'none'}; PubMed references {l.get('n_references', 0)}; "
            f"patent identifiers listed {p.get('n_patent_ids_listed', 0)}.")


def main() -> None:
    prop = json.loads((ROOT / "knowledge.json").read_text())["records"]
    rich = json.loads((ROOT / "knowledge_10k_rich.json").read_text())["records"]
    prop_lines = [{"entity_id": e, "text": _prop_text(d)} for e, d in sorted(prop.items())]
    assoc = {e: d for e, d in rich.items() if _any_assoc(d)}
    assoc_lines = [
        {"entity_id": e, "text": re.sub(re.escape(prop[e]["name"]), "[MOLECULE]", _assoc_text(assoc[e]), flags=re.I)}
        for e in sorted(assoc)
    ]
    (ROOT / "knowledge_text_property.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in prop_lines))
    (ROOT / "knowledge_text_assoc.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in assoc_lines))
    ct = Counter(x["text"] for x in assoc_lines)
    audit = {
        "property_cards": len(prop_lines), "property_unique_texts": len({x["text"] for x in prop_lines}),
        "assoc_cards": len(assoc_lines), "assoc_unique_texts": len(ct),
        "assoc_duplicate_text_groups": sum(v > 1 for v in ct.values()),
        "missing_association_entities": len(prop) - len(assoc),
        "missing_association_from_rich": len(rich) - len(assoc),
        "identifier_removed": "properties text excludes name/cid/iupac_name; association text uses only aggregate counts and assay names",
        "assoc_name_masked": "entity name substrings replaced by [MOLECULE] in association text",
    }
    Path("reports/v4_knowledge_text_audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n")
    print(audit)


if __name__ == "__main__":
    main()
