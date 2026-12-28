#!/usr/bin/env python3
"""Run DECIMER over the seed images; execute with the separate .venv-ocsr python."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/sample"))
    parser.add_argument("--out", type=Path, default=Path("data/sample/ocsr_decimer_predictions.json"))
    parser.add_argument("--cache", type=Path, default=Path(".ocsr_cache"))
    args = parser.parse_args()
    os.environ.setdefault("PYSTOW_HOME", str(args.cache.resolve()))

    import DECIMER

    image_rows = []
    with (args.data / "modalities.jsonl").open(encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                row = json.loads(line)
                if row.get("modality") == "image":
                    image_rows.append(row)
    records = []
    for i, row in enumerate(image_rows, 1):
        path = args.data / row["value"]
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        started = time.perf_counter()
        try:
            predicted = DECIMER.predict_SMILES(str(path))
            error = None
        except Exception as exc:  # record pred errors rather than dropping images
            predicted = None
            error = f"{type(exc).__name__}: {exc}"
        elapsed = time.perf_counter() - started
        records.append(
            {
                "entity_id": row["entity_id"],
                "image": row["value"],
                "image_sha256": digest,
                "predicted_smiles": predicted,
                "elapsed_sec": round(elapsed, 3),
                "error": error,
            }
        )
        print(f"[{i}/{len(image_rows)}] {row['entity_id']} {elapsed:.1f}s -> {predicted!r}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(
            {
                "model": "DECIMER-V2",
                "package": "DECIMER",
                "version": getattr(DECIMER, "__version__", "unknown"),
                "model_url": "https://github.com/Kohulan/DECIMER-Image_Transformer",
                "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "n_images": len(records),
                "records": records,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
