#!/usr/bin/env python3
"""D1: freeze V4 baseline configuration, data versions, hashes, environment and examples."""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
from datetime import date
from pathlib import Path

import torch


def sha(p: Path) -> str:
    h = hashlib.sha256(); h.update(p.read_bytes()); return h.hexdigest()


def main() -> None:
    v4 = json.loads(Path("data/pubchem_100k/splits_v4.json").read_text())
    weights = {}
    for s in (42, 43, 44):
        p = Path(f"artifacts/v4_gine_super/v4_scaffold_pretrained_seed{s}_e5.pt")
        weights[f"gine_sup_seed{s}"] = {"path": str(p), "sha256": sha(p), "bytes": p.stat().st_size}
    extra = [
        "artifacts/v4_image_alignment/finetune_seed42.pt",
        "artifacts/v4_text_alignment/name_seed42.pt",
        "artifacts/v4_reaction_baseline/reaction_seed42.pt",
    ]
    for x in extra: weights[Path(x).stem] = {"path": x, "sha256": sha(Path(x)), "bytes": Path(x).stat().st_size}
    env = {"python": sys.version.split()[0], "torch": torch.__version__, "platform": platform.platform(),
           "mps": bool(torch.backends.mps.is_available()), "device": "cpu/mps"}
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"]).decode().strip()
    dirty = bool(subprocess.check_output(["git", "status", "--porcelain"]).strip())
    d2 = json.loads(Path("reports/v4_d2_unified_eval.json").read_text())
    bundle = {
        "name": "v4-frozen-baseline-bundle-v1", "created": date.today().isoformat(),
        "status": "reportable frozen baseline; no unified model passed the V4 gate",
        "code_commit": commit, "worktree_dirty_at_freeze": dirty,
        "seeds": [42, 43, 44],
        "data": {"splits_v4_sha256": sha(Path("data/pubchem_100k/splits_v4.json")),
                 "eval_index_sha256": sha(Path("data/eval_v4/index.json")),
                 "candidate_library_sha256": sha(Path("data/eval_v4/candidate_library.json")),
                 "modalities_sha256": sha(Path("data/pubchem_100k/modalities.jsonl"))},
        "protocols": {"main": "scaffold_split_v4", "entity_protocol": "entity_split (legacy copy, not used for scaffold claim)",
                      "n_scaffold_val_valid": 7791, "n_scaffold_test_valid": 8019,
                      "test_policy": "frozen holdout; never tuned on"},
        "weights": weights,
        "selection": "validation-only: GINE+SupCon 3 seeds is best verified structure model; no shared model passed",
        "key_metrics": {"gine_sup_val_hit1_mean": 0.873486, "gine_sup_test_tieaware_hit1": d2["tie_aware"]["seed_hit1_mean"],
                         "morgan_test_tieaware_hit1": d2["tie_aware"]["morgan_hit1"]},
        "environment": env,
        "example_sources": ["reports/v4_image_error_analysis.json", "reports/v4_d2_unified_eval.json",
                            "artifacts/v4_d2_per_query_test.npz", "data/eval_v4/index.json"],
        "notes": ["best available frozen baseline, not a winning unified multimodal model",
                  "artifact_hashes.json remains canonical full list"],
    }
    Path("reports/v4_frozen_bundle.json").write_text(json.dumps(bundle, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(bundle, ensure_ascii=False, indent=2)[:3000])


if __name__ == "__main__":
    main()
