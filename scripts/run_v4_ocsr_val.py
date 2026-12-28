#!/usr/bin/env python3
"""Run DECIMER OCSR on a deterministic V4 validation subset. Execute with .venv-ocsr python."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import time
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n", type=int, default=5)
    ap.add_argument("--seed", type=int, default=20261226)
    ap.add_argument("--out", type=Path, default=Path("data/eval_v4/ocsr_decimer_val_predictions.json"))
    args = ap.parse_args()
    os.environ.setdefault("PYSTOW_HOME", str(Path(".ocsr_cache").resolve()))
    import DECIMER
    root = Path("data/pubchem_100k")
    qids = json.loads(Path("data/eval_v4/image_to_structure_val.json").read_text())["query_ids"]
    chosen = random.Random(args.seed).sample(qids, args.n)
    img = {}
    for line in (root / "modalities.jsonl").open():
        m = json.loads(line)
        if m["modality"] == "image" and m["entity_id"] in set(chosen):
            img[m["entity_id"]] = m["value"]
    records = []; t0 = time.time()
    for i, eid in enumerate(chosen, 1):
        p = root / img[eid]; t = time.time()
        try:
            smi = DECIMER.predict_SMILES(str(p)); err = None
        except Exception as exc:  # record failure, keep going
            smi = None; err = f"{type(exc).__name__}: {exc}"
        records.append({"entity_id": eid, "image": img[eid], "image_sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
                        "predicted_smiles": smi, "error": err, "elapsed_sec": round(time.time() - t, 3)})
        if i <= 5 or i % 25 == 0:
            print(f"{i}/{len(chosen)} {eid} {time.time()-t:.2f}s", flush=True)
    args.out.write_text(json.dumps({"model": "DECIMER-V2", "version": getattr(DECIMER, "__version__", "unknown"),
                                    "n_images": len(records), "seed": args.seed, "total_sec": round(time.time()-t0, 1),
                                    "records": records}, ensure_ascii=False, indent=2) + "\n")
    print("wrote", args.out, "total", round(time.time()-t0, 1), "s")


if __name__ == "__main__":
    main()
