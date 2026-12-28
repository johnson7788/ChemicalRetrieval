#!/usr/bin/env python3
"""Rebuild reports/artifact_hashes.json after P0 model/data regeneration."""

from __future__ import annotations

import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path


def main() -> None:
    out = Path("reports/artifact_hashes.json")
    artifacts = sorted(
        p for p in Path("artifacts").rglob("*")
        if p.is_file() and p.suffix in {".pt", ".json"}
    )
    data = [
        Path("data/sample/entities.jsonl"),
        Path("data/sample/modalities.jsonl"),
        Path("data/sample/manifest.json"),
        Path("data/sample/splits.json"),
        Path("data/sample/coverage.json"),
        Path("data/sample/knowledge.json"),
        Path("data/sample/reaction_links.json"),
        Path("data/sample/ocsr_decimer_predictions.json"),
        Path("data/reactions/ord_seed/manifest.json"),
        Path("data/reactions/ord_seed/reactions.jsonl"),
        Path("data/reactions/ord_50k/manifest.json"),
        Path("data/reactions/ord_50k/reactions.jsonl"),
        Path("data/reactions/ord_50k/splits.json"),
        Path("data/reactions/ord_50k/source_files.json"),
        Path("data/pubchem_100k/manifest.json"),
        Path("data/pubchem_100k/coverage.json"),
        Path("data/pubchem_100k/splits.json"),
        Path("data/pubchem_100k/splits_v4.json"),
        Path("data/pubchem_100k/v4_candidate_pool.json"),
        Path("data/reactions/ord_50k/splits_v4.json"),
        Path("data/pubchem_100k/evaluation_protocol.json"),
        Path("data/pubchem_100k/entities.jsonl"),
        Path("data/pubchem_100k/modalities.jsonl"),
        Path("data/pubchem_100k/descriptions_deid.jsonl"),
        Path("data/pubchem_100k/knowledge_text_property.jsonl"),
        Path("data/pubchem_100k/knowledge_text_assoc.jsonl"),
        Path("data/pubchem_100k/knowledge.json"),
        Path("data/pubchem_100k/knowledge_10k_rich.json"),
        Path("data/pubchem_100k/knowledge_10k_rich_stats.json"),
    ]
    data += sorted(Path("data/eval_v4").glob("*.json"))
    data += sorted(Path("data/v5_external").glob("*.jsonl"))
    files = {}
    for p in artifacts + data:
        files[str(p)] = {
            "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
            "bytes": p.stat().st_size,
        }
    payload = {
        "schema_version": 2,
        "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"]).decode().strip(),
        "n_files": len(files),
        "n_weights": sum(1 for p in files if p.endswith(".pt")),
        "files": files,
        "deprecated": [
            "artifacts/reranker/{triplet,listwise}.pt (v1 leaky candidate pool) removed",
            "reports/reranker_comparison.{json,md} (v1) marked DEPRECATED; use *_v2",
            "Previous artifact_hashes.json superseded by this regenerated manifest after P0 fixes",
        ],
    }
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {out}: {payload['n_files']} files, {payload['n_weights']} checkpoints")


if __name__ == "__main__":
    main()
