"""Retrieval metrics used by the reproducible benchmark."""

from __future__ import annotations

import random
from typing import Iterable, Mapping, Sequence


def recall_at_k(
    ranked_ids: Sequence[str],
    relevant_ids: Iterable[str],
    k: int,
) -> float:
    """Fraction of all relevant IDs that occur in the top k."""

    if k < 1:
        raise ValueError("k must be >= 1")
    relevant = set(relevant_ids)
    if not relevant:
        return 0.0
    return len(set(ranked_ids[:k]) & relevant) / len(relevant)


def hit_rate_at_k(
    ranked_ids: Sequence[str],
    relevant_ids: Iterable[str],
    k: int,
) -> float:
    """1.0 if at least one relevant ID occurs in the top k, else 0.0."""

    if k < 1:
        raise ValueError("k must be >= 1")
    return float(bool(set(ranked_ids[:k]) & set(relevant_ids)))


def mean_reciprocal_rank(
    ranked_ids: Sequence[str],
    relevant_ids: Iterable[str],
) -> float:
    relevant = set(relevant_ids)
    for rank, entity_id in enumerate(ranked_ids, 1):
        if entity_id in relevant:
            return 1.0 / rank
    return 0.0


def aggregate_metrics(
    rows: Sequence[Mapping[str, float]],
) -> dict[str, float | None]:
    """Average metric rows over all queries."""

    if not rows:
        return {"n_queries": 0}
    result: dict[str, float | None] = {"n_queries": len(rows)}
    keys = sorted({key for row in rows for key in row})
    for key in keys:
        values = [float(row[key]) for row in rows if key in row]
        result[key] = round(sum(values) / len(values), 6) if values else None
    return result


def bootstrap_ci(
    values: Sequence[float],
    *,
    n_resamples: int = 1000,
    seed: int = 20261224,
    alpha: float = 0.05,
) -> dict[str, float | int]:
    """Deterministic percentile bootstrap CI for a mean over queries."""

    vals = [float(v) for v in values]
    if not vals:
        raise ValueError("bootstrap_ci requires at least one value")
    if not 0 < alpha < 1 or n_resamples < 1:
        raise ValueError("invalid alpha or n_resamples")
    n = len(vals)
    rng = random.Random(seed)
    means = sorted(
        sum(rng.choice(vals) for _ in range(n)) / n for _ in range(n_resamples)
    )

    def quantile(q: float) -> float:
        pos = (len(means) - 1) * q
        lo = int(pos)
        hi = min(lo + 1, len(means) - 1)
        return means[lo] + (means[hi] - means[lo]) * (pos - lo)

    return {
        "mean": round(sum(vals) / n, 6),
        "ci_low": round(quantile(alpha / 2), 6),
        "ci_high": round(quantile(1 - alpha / 2), 6),
        "n": n,
        "n_resamples": n_resamples,
        "seed": seed,
    }
