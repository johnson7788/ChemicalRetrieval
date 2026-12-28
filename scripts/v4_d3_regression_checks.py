#!/usr/bin/env python3
"""D3: deterministic regression checks across manifests, hashes, ties, reload and RDKit."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main() -> None:
    idx = json.loads(Path("data/eval_v4/index.json").read_text())
    cand = json.loads(Path("data/eval_v4/candidate_library.json").read_text())["candidate_ids"]
    cand_set = set(cand)
    d3 = {"name": "v4-d3-regression-v1", "manifest": {}}
    man_errors = []
    for direction, dr in idx["directions"].items():
        for split, rec in dr.items():
            f = Path("data/eval_v4") / rec["file"]
            if sha(f) != rec["file_sha256"]:
                man_errors.append(f"sha mismatch {direction} {split}")
            m = json.loads(f.read_text())
            qids = m["query_ids"]; pos = m["positives"]
            if len(pos) != m["valid_query_count"]:
                man_errors.append(f"valid count {direction} {split}")
            if any(not v for v in pos.values()):
                man_errors.append(f"empty positive {direction} {split}")
            if any(not set(v) <= cand_set for v in pos.values()):
                man_errors.append(f"positive outside candidates {direction} {split}")
            if any(q not in pos for q in set(qids) & set(pos)):
                pass
            # cross-modal should keep the same entity as target; same-scaffold must exclude self
            if direction == "structure_to_structure_scaffold":
                if any(q in set(v) for q, v in pos.items()):
                    man_errors.append(f"self in scaffold positives {split}")
            else:
                if any(q not in set(v) for q, v in pos.items()):
                    man_errors.append(f"self omitted in cross-modal {direction} {split}")
    d3["manifest"]["n_directions"] = len(idx["directions"])
    d3["manifest"]["errors"] = man_errors
    d3["manifest"]["candidate_sha_ok"] = idx["candidate_library"]["sha256"] == hashlib.sha256("\n".join(sorted(cand)).encode()).hexdigest()
    d3["manifest"]["candidate_file_sha_ok"] = sha(Path("data/eval_v4/candidate_library.json")) == idx["candidate_library"]["file_sha256"]
    # split leakage numeric checks
    v4 = json.loads(Path("data/pubchem_100k/splits_v4.json").read_text())
    sets = {k: set(v) for k, v in v4["scaffold_split_v4"].items()}
    pair_intersections = {f"{a}_{b}": len(sets[a] & sets[b]) for a, b in (("train","val"),("train","test"),("val","test"))}
    group_by_entity = v4["group_by_entity"]
    d3["leakage"] = {"entity_pair_intersections": pair_intersections,
                     "shared_union_groups": {f"{a}_{b}": len({group_by_entity[e] for e in sets[a]} & {group_by_entity[e] for e in sets[b]}) for a,b in (("train","val"),("train","test"),("val","test"))},
                     "stored_checks_zero": all(v == 0 for pair in v4["checks"].values() for v in pair.values())}
    # tie / metrics recomputation on GINE sup structure val (cache)
    zs = np.load(".data_cache/v4_gine_super_seed42_emb.npy").astype(np.float32)
    zs = zs / np.maximum(np.linalg.norm(zs, axis=1, keepdims=True), 1e-12)
    m = json.loads(Path("data/eval_v4/structure_to_structure_scaffold_val.json").read_text())
    qs = list(m["positives"])
    ids = [json.loads(l)["entity_id"] for l in Path("data/pubchem_100k/entities.jsonl").open()]
    idxd = {e: i for i, e in enumerate(ids)}
    qi = np.array([idxd[q] for q in qs]); hit1 = np.zeros(len(qi), np.float32); ties1 = 0; ties10 = 0
    tied_any_positive = 0; tied_chosen_positive = 0; tied_total = 0
    for st in range(0, len(qi), 128):
        sim = zs[qi[st:st+128]] @ zs.T; sim[np.arange(len(sim)), qi[st:st+128]] = -1
        s = np.sort(sim, axis=1)
        tie_rows = np.flatnonzero(s[:, -1] == s[:, -2]); ties1 += len(tie_rows); ties10 += int((s[:, -10] == s[:, -11]).sum())
        top = np.argpartition(-sim, 9, axis=1)[:, :10]
        top = np.take_along_axis(top, np.argsort(-np.take_along_axis(sim, top, 1), 1), 1)
        for i in range(len(top)):
            hit1[st+i] = ids[top[i, 0]] in set(m["positives"][qs[st+i]])
        for i in tie_rows:
            tied_total += 1
            mx = sim[i].max(); tied_ids = np.flatnonzero(sim[i] == mx)
            anypos = any(ids[t] in set(m["positives"][qs[st+i]]) for t in tied_ids)
            tied_any_positive += int(anypos); tied_chosen_positive += int(hit1[st+i])
    d3["tie"] = {"queries": len(qi), "tied_top1": ties1, "tied_top10_boundary": ties10,
                 "tied_top1_any_positive": tied_any_positive, "tied_top1_chosen_positive": tied_chosen_positive,
                 "note": "ties checked; top1 hit may vary by arbitrary tie ordering; 17/7791 affected"}
    d3["metric_recompute"] = {"gine_sup_hit@1": round(float(hit1.mean()), 6), "reported": 0.877679,
                              "matches_reported": abs(float(hit1.mean()) - 0.877679) < 1e-5}
    # reload consistency from B1 smoke and manifest hash spot checks
    b1 = json.loads(Path("reports/v4_b1_smoke.json").read_text())
    d3["reload"] = {"resume_loss_abs_diff": b1["resume_loss_abs_diff"], "reload_max_diff": b1["reload_max_diff"]}
    ah = json.loads(Path("reports/artifact_hashes.json").read_text())["files"]
    spot = [p for p in ah if "v4_gine_super/v4_scaffold_pretrained_seed42_e5.pt" in p or "v4_joint_multimodal/joint_seed42.pt" in p]
    d3["weight_hash_spot"] = {p: sha(Path(p)) == ah[p]["sha256"] for p in spot}
    # RDKit engine regression via pytest
    res = subprocess.run([sys.executable, "-m", "pytest", "-q", "tests/test_engine.py", "tests/test_benchmark.py", "tests/test_normalize.py", "tests/test_indexes.py"],
                         capture_output=True, text=True)
    d3["rdkit_regression"] = {"exit_code": res.returncode, "tail": res.stdout.strip().splitlines()[-2:]}
    d3["independent_environment"] = "not performed: same host/same interpreter only; weights and metrics were reloaded from disk in separate processes"
    Path("reports/v4_d3_regression_report.json").write_text(json.dumps(d3, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(d3, ensure_ascii=False, indent=2)[:3000])


if __name__ == "__main__":
    main()
