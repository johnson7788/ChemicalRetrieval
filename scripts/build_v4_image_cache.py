#!/usr/bin/env python3
"""Cache V4 100k structure images as 64x64 uint8 grayscale (same resize as load_structure_image)."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
from PIL import Image


def main() -> None:
    root = Path("data/pubchem_100k")
    ents = [json.loads(l) for l in (root / "entities.jsonl").open()]
    ids = [e["entity_id"] for e in ents]; idx = {e: i for i, e in enumerate(ids)}
    paths = {}
    for line in (root / "modalities.jsonl").open():
        m = json.loads(line)
        if m["modality"] == "image": paths[m["entity_id"]] = m["value"]
    out = Path(".data_cache/v4_image64_u8.npy"); out.parent.mkdir(parents=True, exist_ok=True)
    arr = np.lib.format.open_memmap(out, mode="w+", dtype=np.uint8, shape=(len(ents), 64, 64))
    t = time.time()
    for eid, i in idx.items():
        with Image.open(root / paths[eid]) as im:
            arr[i] = np.asarray(im.convert("L").resize((64, 64)), dtype=np.uint8)
    arr.flush(); del arr
    print({"file": str(out), "shape": [len(ents), 64, 64], "seconds": round(time.time() - t, 1),
           "size_mb": round(out.stat().st_size / 1e6, 1)})


if __name__ == "__main__":
    main()
