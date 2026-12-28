#!/usr/bin/env python3
"""V5-0: build a PubChem external holdout disjoint from V4 (structure-only cohort)."""

from __future__ import annotations

import hashlib
import json
import time
import urllib.request
from datetime import date
from pathlib import Path

import numpy as np
from rdkit import Chem

from chemretrieval.normalize import scaffold_smiles


def fetch(cids: list[int]) -> list[dict]:
    url = ("https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/cid/" + ",".join(map(str, cids))
           + "/property/ConnectivitySMILES,InChIKey,Title/JSON")
    for attempt in range(5):
        try:
            with urllib.request.urlopen(url, timeout=120) as r:
                return json.load(r)["PropertyTable"]["Properties"]
        except Exception as exc:
            print("retry", attempt + 1, type(exc).__name__, flush=True)
            if attempt == 4: raise
            time.sleep([2, 5, 10, 20][attempt])


def main() -> None:
    t0 = time.time(); out = Path("data/v5_external"); out.mkdir(parents=True, exist_ok=True)
    v4 = [json.loads(l) for l in Path("data/pubchem_100k/entities.jsonl").open()]
    v4_ik = {e["inchi_key"] for e in v4}; v4_conn = {e["inchi_key"].split("-")[0] for e in v4}
    vs = json.loads(Path("data/pubchem_100k/splits_v4.json").read_text())
    v4_scaf = set(vs["scaffold_by_entity"].values())
    rng = np.random.default_rng(20261226)
    cids = rng.choice(np.arange(200000, 500000), size=6000, replace=False).tolist()
    props = []
    for st in range(0, len(cids), 50):
        props.extend(fetch(cids[st:st+50]))
        time.sleep(.2)
        print("fetched", len(props), round(time.time()-t0,1), flush=True)
    accepted = []; why = {"invalid": 0, "duplicate": 0, "v4_inchikey": 0, "v4_connectivity": 0, "v4_scaffold": 0}
    seen = set()
    for p in props:
        smi = p.get("ConnectivitySMILES")
        mol = Chem.MolFromSmiles(smi) if smi else None
        if mol is None: why["invalid"] += 1; continue
        can = Chem.MolToSmiles(mol, isomericSmiles=True)
        ik = p.get("InChIKey", "")
        if ik in v4_ik: why["v4_inchikey"] += 1; continue
        if ik.split("-")[0] in v4_conn: why["v4_connectivity"] += 1; continue
        sc = scaffold_smiles(can) or "__ACYCLIC__"
        if sc in v4_scaf: why["v4_scaffold"] += 1; continue
        if can in seen: why["duplicate"] += 1; continue
        seen.add(can)
        accepted.append({"entity_id": f"pubchem:CID{p['CID']}", "canonical_smiles": can,
                         "inchi_key": ik, "name": p.get("Title") or "",
                         "source": "PubChem PUG REST", "source_id": str(p["CID"]), "scaffold": sc})
    # Use first 2000 accepted as the external structure evaluation cohort.
    accepted = accepted[:2000]
    (out/"entities.jsonl").write_text("".join(json.dumps(e, ensure_ascii=False) + "\n" for e in accepted))
    ids = [e["entity_id"] for e in accepted]
    rep = {"name": "v5-external-holdout-v1", "date": date.today().isoformat(),
           "source": "PubChem PUG REST property/ConnectivitySMILES,InChIKey,Title",
           "sampling": {"seed": 20261226, "cid_range": [200000, 499999], "n_sampled": len(cids)},
           "retrieved": len(props), "accepted": len(accepted), "excluded": why,
           "disjoint_from": "all V4 splits by InChIKey full, connectivity block, and Bemis-Murcko scaffold (stronger than test-only)",
           "files": {"entities": str(out/"entities.jsonl")}, "entity_sha256": hashlib.sha256((out/"entities.jsonl").read_bytes()).hexdigest(),
           "n_entities": len(ids), "query_ids": ids, "candidate_ids": ids,
           "query_ids_sha256": hashlib.sha256("\n".join(ids).encode()).hexdigest(),
           "scaffold_disjoint_v4": True,
           "modalities": "structure-only currently; external image/name/description not fetched",
           "constraints": "not for model selection; final external confirmation only after freezing; V4 test already viewed cannot be external"}
    Path("reports/v5_external_holdout.json").write_text(json.dumps(rep, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({k: rep[k] for k in ["n_sampled" if False else "retrieved","accepted","excluded","n_entities"]}, ensure_ascii=False), round(time.time()-t0,1), flush=True)


if __name__ == "__main__":
    main()
