#!/usr/bin/env python3
"""Fingerprint baseline retrieval evaluation at 100k scale (two holdout scopes)."""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from chemretrieval.fingerprints import MorganEncoder
from chemretrieval.retrieval.metrics import bootstrap_ci
from chemretrieval.schema import MoleculeEntity


def _load_entities():
    with open("data/pubchem_100k/entities.jsonl", encoding="utf-8") as fh:
        return [MoleculeEntity.from_dict(json.loads(line)) for line in fh]


def evaluate_split(
    name: str,
    qidx: np.ndarray,
    label_codes: np.ndarray,
    X: np.ndarray,
    sums: np.ndarray,
    *,
    top_k: int = 10,
    chunk: int = 256,
) -> dict:
    """All-100k-gallery same-scaffold retrieval for eligible queries only."""

    n = len(label_codes)
    full_counts = np.bincount(label_codes, minlength=label_codes.max() + 1)
    # exclude self: query is same scaffold by definition
    rel_count = full_counts[label_codes[qidx]] - 1
    eligible_mask = rel_count > 0
    query_indices = qidx[eligible_mask]
    nq = len(query_indices)
    hits = {k: np.zeros(nq, dtype=np.float32) for k in (1, 5, 10)}
    rr10 = np.zeros(nq, dtype=np.float32)
    relevant_total = int(rel_count[eligible_mask].sum())
    relevant_in_top10 = 0
    started = time.time()
    for start in range(0, nq, chunk):
        qi = query_indices[start : start + chunk]
        q = X[qi]
        inter = q @ X.T
        union = sums[qi, None] + sums[None, :] - inter
        sim = np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)
        sim[np.arange(len(qi)), qi] = -1.0
        top = np.argpartition(-sim, top_k - 1, axis=1)[:, :top_k]
        # order the 10 candidates so hit@1/@5 is well defined
        top_scores = np.take_along_axis(sim, top, axis=1)
        order = np.argsort(-top_scores, axis=1)
        top = np.take_along_axis(top, order, axis=1)
        rel = label_codes[top] == label_codes[qi, None]
        for k in (1, 5, 10):
            hits[k][start : start + len(qi)] = rel[:, :k].any(axis=1)
        first = np.argmax(rel, axis=1)
        got = rel.any(axis=1)
        rr10[start : start + len(qi)] = np.where(got, 1.0 / (first + 1), 0.0)
        relevant_in_top10 += int(rel.sum())
        if (start // chunk) % 5 == 0:
            print(
                f"[{name}] {min(start+chunk,nq)}/{nq} {round(time.time()-started,1)}s",
                flush=True,
            )
    out = {
        "split": name,
        "query_count": len(qidx),
        "eligible_query_count": int(eligible_mask.sum()),
        "excluded_no_same_scaffold_candidate": int((~eligible_mask).sum()),
        "n_relevant_total": relevant_total,
        "mean_relevant_per_query": round(relevant_total / nq, 3),
        "candidate_gallery_size": int(n),
        "labels": "same Bemis-Murcko scaffold; query itself excluded from candidates",
        "hit@1": round(float(hits[1].mean()), 6),
        "hit@5": round(float(hits[5].mean()), 6),
        "hit@10": round(float(hits[10].mean()), 6),
        "mrr@10": round(float(rr10.mean()), 6),
        "micro_recall@10": round(relevant_in_top10 / max(1, relevant_total), 8),
        "bootstrap_ci_95": {
            "hit@1": bootstrap_ci(hits[1].tolist(), n_resamples=1000, seed=20261224),
            "hit@5": bootstrap_ci(hits[5].tolist(), n_resamples=1000, seed=20261224),
            "hit@10": bootstrap_ci(hits[10].tolist(), n_resamples=1000, seed=20261224),
            "mrr@10": bootstrap_ci(rr10.tolist(), n_resamples=1000, seed=20261224),
        },
        "positive_count_distribution": dict(
            Counter(map(int, rel_count[eligible_mask])) .most_common(10)
        ),
    }
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, default=Path("reports/scale_fingerprint_baseline.json"))
    parser.add_argument("--md", type=Path, default=Path("reports/scale_fingerprint_baseline.md"))
    parser.add_argument("--top-k", type=int, default=10)
    args = parser.parse_args()
    t0 = time.time()
    ents = _load_entities()
    enc = MorganEncoder()
    X = enc.encode_entities(ents).astype(np.float32)
    sums = X.sum(axis=1).astype(np.float32)
    print(f"encoded {X.shape} in {round(time.time()-t0,1)}s", flush=True)
    ids = [e.entity_id for e in ents]
    idx = {eid: i for i, eid in enumerate(ids)}
    splits = json.loads(Path("data/pubchem_100k/splits.json").read_text())
    scaffold = splits["scaffold_by_entity"]
    names = sorted(set(scaffold.values()))
    code = {s: i for i, s in enumerate(names)}
    label_codes = np.array([code[scaffold[e]] for e in ids], dtype=np.int32)

    result = {}
    for split_name, split_key in (("entity_level", "entity_split"), ("scaffold_level", "scaffold_split")):
        qids = splits[split_key]["test"]
        qidx = np.array([idx[e] for e in qids], dtype=np.int64)
        result[split_name] = evaluate_split(
            split_name, qidx, label_codes, X, sums, top_k=args.top_k
        )
    report = {
        "name": "chemretrieval-scale-fingerprint-baseline-v1",
        "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "dataset": "data/pubchem_100k",
        "method": "Morgan radius=2, 2048 bits, includeChirality=True; Tanimoto top-10 over 100k gallery",
        "seed": 42,
        "results": result,
        "notes": [
            "Candidates: all 100k structures, query itself excluded.",
            "Relevance = same Bemis-Murcko scaffold. At 100k this is very unbalanced (mean 7,538 positives for entity-test eligible queries); report hit@k/MRR@10 as the headline, not Recall@k.",
            "Query bootstrap CI: 1000 resamples, seed=20261224.",
        ],
    }
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    lines = [
        "# 100k Morgan/Tanimoto 规模基线",
        "",
        "候选：全部 100,000 结构（排除自身）；相关性=同 Bemis-Murcko 骨架。只有存在同骨架候选的查询纳入。",
        "100k 中 same-scaffold 正例非常不平衡（entity-test 平均数千相关），因此用 Hit@k / MRR@10 作标题，micro Recall@10 同时给出。",
        "",
        "| 范围 | eligible queries | Hit@1 | Hit@5 | Hit@10 | MRR@10 | micro Recall@10 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for k, v in result.items():
        lines.append(
            f"| {k} | {v['eligible_query_count']} | {v['hit@1']:.4f} | {v['hit@5']:.4f} | "
            f"{v['hit@10']:.4f} | {v['mrr@10']:.4f} | {v['micro_recall@10']:.6f} |"
        )
    lines += ["", "Bootstrap 95% CI 完整字段见 JSON。", ""]
    args.md.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
